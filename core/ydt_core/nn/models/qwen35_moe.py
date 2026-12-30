from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast

import attrs
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig as HFQwen3_5MoeConfig,
)
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeTextConfig as HFQwen3_5MoeTextConfig,
)

from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
    hf_layer_types_to_ydt_full_attention_layers,
    require_default_rope_parameters,
    ydt_full_attention_layers_to_hf_layer_types,
)
from ydt_core.nn.models.language_model import fill_transformer_defaults
from ydt_core.nn.models.qwen3_next import (
    Qwen3MoENextGatedSharedExpertSwiGLUConfig,
    Qwen3MoENextMoEConfig,
    Qwen3MoENextOutputRMSNormConfig,
    Qwen3MoENextRMSNormConfig,
    Qwen3MoENextRouterConfig,
)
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
from ydt_core.nn.modules.moe.experts import (
    MoESwiGLUConfig,
)
from ydt_core.nn.modules.moe.router import (
    LoadBalancingLossConfig,
)
from ydt_core.nn.modules.norm import (
    RMSNorm,
    require_uniform_norm_eps,
)
from ydt_core.nn.modules.rope import MRoPE, MRoPEConfig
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

if TYPE_CHECKING:
    from transformers.modeling_rope_utils import RopeParameters


@attrs.define(slots=False)
class Qwen35GatedDeltaNetConfig(GatedDeltaNetConfigBase["Qwen35GatedDeltaNet"]):
    bias: Literal[False] = False
    o_norm: Qwen3MoENextOutputRMSNormConfig = attrs.field(
        factory=Qwen3MoENextOutputRMSNormConfig,
        converter=attrs.Converter(fill_o_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "Qwen35GatedDeltaNet":
        return Qwen35GatedDeltaNet(self)


class Qwen35GatedDeltaNet(GatedDeltaNet):
    o_norm: RMSNorm


@attrs.define(slots=False)
class Qwen35MoELinearTransformerBlockConfig(
    SparseTransformerBlockConfigBase["Qwen35MoELinearTransformerBlock"]
):
    pre_attn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: Qwen35GatedDeltaNetConfig = attrs.field(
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
    ) -> "Qwen35MoELinearTransformerBlock":
        return Qwen35MoELinearTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen35MoELinearTransformerBlock(SparseTransformerBlock):
    config: Qwen35MoELinearTransformerBlockConfig

    def __init__(
        self,
        config: Qwen35MoELinearTransformerBlockConfig,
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


@attrs.define(slots=False)
class Qwen35MoEMRoPEConfig(MRoPEConfig):
    theta: float = 10000000.0
    interleaved: Literal[False] = False
    mrope_section: list[int] = attrs.field(factory=lambda: [11, 11, 10])
    mrope_interleaved: Literal[True] = True


@attrs.define(slots=False)
class Qwen35MoEGatedGroupedQueryAttentionConfig(
    GroupedQueryAttentionConfigBase["Qwen35MoEGatedGroupedQueryAttention"]
):
    bias: Literal[False] = False
    rope: Qwen35MoEMRoPEConfig = attrs.field(
        factory=Qwen35MoEMRoPEConfig,
        converter=attrs.Converter(fill_rope_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    qk_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_qk_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    causal: Literal[True] = True
    gated: Literal[True] = True

    def build_module(self) -> "Qwen35MoEGatedGroupedQueryAttention":
        return Qwen35MoEGatedGroupedQueryAttention(self)


class Qwen35MoEGatedGroupedQueryAttention(GroupedQueryAttention):
    config: Qwen35MoEGatedGroupedQueryAttentionConfig

    def __init__(self, config: Qwen35MoEGatedGroupedQueryAttentionConfig):
        super().__init__(config=config)

    rope: MRoPE
    q_norm: RMSNorm
    k_norm: RMSNorm


@attrs.define(slots=False)
class Qwen35MoEGQATransformerBlockConfig(
    SparseTransformerBlockConfigBase["Qwen35MoEGQATransformerBlock"]
):
    pre_attn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: Qwen35MoEGatedGroupedQueryAttentionConfig = attrs.field(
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
    ) -> "Qwen35MoEGQATransformerBlock":
        return Qwen35MoEGQATransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen35MoEGQATransformerBlock(SparseTransformerBlock):
    config: Qwen35MoEGQATransformerBlockConfig

    def __init__(
        self,
        config: Qwen35MoEGQATransformerBlockConfig,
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
    attention: Qwen35MoEGatedGroupedQueryAttention
    pre_ffn_norm: RMSNorm


@attrs.define(slots=False)
class Qwen35MoETransformerConfig(
    HybridBlockTransformerConfigBase[
        Qwen35MoEGQATransformerBlockConfig,
        Qwen35MoELinearTransformerBlockConfig,
        "Qwen35MoETransformer",
    ]
):
    bias: Literal[False] = False
    full_attention_block: Qwen35MoEGQATransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    linear_attention_block: Qwen35MoELinearTransformerBlockConfig = attrs.field(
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
            model_name="Qwen3.5-MoE",
        )

        full_feed_forward = self.full_attention_block.feed_forward
        linear_feed_forward = self.linear_attention_block.feed_forward
        if full_feed_forward != linear_feed_forward:
            raise ValueError(
                "Qwen3.5-MoE requires the same MoE config in full-attention and "
                "linear-attention blocks"
            )

    def build_module(self) -> "Qwen35MoETransformer":
        return Qwen35MoETransformer(self)


class Qwen35MoETransformer(Transformer):
    config: Qwen35MoETransformerConfig

    def __init__(self, config: Qwen35MoETransformerConfig):
        super().__init__(config=config)

    blocks: TransformerBlockDict[
        Qwen35MoEGQATransformerBlock | Qwen35MoELinearTransformerBlock
    ]
    norm: RMSNorm


@attrs.define(slots=False)
class Qwen35MoELanguageModelConfig(
    LanguageModelConfigBase["Qwen35MoELanguageModel"],
    HFConfigConvertible[HFQwen3_5MoeTextConfig],
):
    type: ClassVar = "Qwen3.5-MoE"
    transformer: Qwen35MoETransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(
        cls, hf_config: HFQwen3_5MoeConfig | HFQwen3_5MoeTextConfig, /
    ) -> Self:
        text_config = (
            hf_config.text_config
            if isinstance(hf_config, HFQwen3_5MoeConfig)
            else hf_config
        )
        if not isinstance(text_config, HFQwen3_5MoeTextConfig):
            raise TypeError("Expected a Qwen3_5MoeTextConfig")
        rope_parameters = require_default_rope_parameters(
            text_config.rope_parameters, model_name="Qwen3.5-MoE"
        )
        check_common_hf_import_constraints(
            model_name="Qwen3.5-MoE",
            hidden_act=text_config.hidden_act,
            attention_dropout=text_config.attention_dropout,
            tie_word_embeddings=text_config.tie_word_embeddings,
        )
        if text_config.attention_bias:
            raise ValueError(
                "Qwen3.5-MoE HF conversion does not support gated attention bias"
            )
        if getattr(text_config, "mlp_only_layers", None):
            raise ValueError("Qwen3.5-MoE YDT model requires every layer to use MoE")
        if text_config.mamba_ssm_dtype != "float32":
            raise ValueError("Qwen3.5-MoE YDT model requires mamba_ssm_dtype='float32'")
        if not rope_parameters.get("mrope_interleaved", True):
            raise ValueError("Qwen3.5-MoE YDT model requires interleaved MRoPE")
        full_attention_layers = hf_layer_types_to_ydt_full_attention_layers(
            text_config.layer_types, num_layers=text_config.num_hidden_layers
        )

        def make_norm() -> Qwen3MoENextRMSNormConfig:
            return Qwen3MoENextRMSNormConfig(
                eps=text_config.rms_norm_eps,
            )

        def make_output_norm() -> Qwen3MoENextOutputRMSNormConfig:
            return Qwen3MoENextOutputRMSNormConfig(
                eps=text_config.rms_norm_eps,
            )

        def make_feed_forward() -> Qwen3MoENextMoEConfig:
            return Qwen3MoENextMoEConfig(
                num_experts=text_config.num_experts,
                top_k=text_config.num_experts_per_tok,
                router=Qwen3MoENextRouterConfig(),
                experts=MoESwiGLUConfig(hidden_dim=text_config.moe_intermediate_size),
                shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                    hidden_dim=text_config.shared_expert_intermediate_size,
                ),
            )

        return cls(
            dim=text_config.hidden_size,
            num_token_embeddings=text_config.vocab_size,
            base_init_std=text_config.initializer_range,
            transformer=Qwen35MoETransformerConfig(
                num_layers=text_config.num_hidden_layers,
                load_balancing_loss=(
                    LoadBalancingLossConfig(coef=text_config.router_aux_loss_coef)
                    if text_config.router_aux_loss_coef not in (None, 0.0)
                    else None
                ),
                full_attention_layers=full_attention_layers,
                full_attention_block=Qwen35MoEGQATransformerBlockConfig(
                    num_experts=text_config.num_experts,
                    top_k=text_config.num_experts_per_tok,
                    pre_attn_norm=make_norm(),
                    attention=Qwen35MoEGatedGroupedQueryAttentionConfig(
                        n_heads=text_config.num_attention_heads,
                        n_kv_heads=text_config.num_key_value_heads,
                        head_dim=text_config.head_dim,
                        qk_norm=make_norm(),
                        rope=Qwen35MoEMRoPEConfig(
                            theta=rope_parameters["rope_theta"],
                            partial_rotary_factor=rope_parameters[
                                "partial_rotary_factor"
                            ],
                            mrope_section=rope_parameters.get(
                                "mrope_section", [11, 11, 10]
                            ),
                        ),
                    ),
                    pre_ffn_norm=make_norm(),
                    feed_forward=make_feed_forward(),
                ),
                linear_attention_block=Qwen35MoELinearTransformerBlockConfig(
                    num_experts=text_config.num_experts,
                    top_k=text_config.num_experts_per_tok,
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

    def to_hf_config(self) -> HFQwen3_5MoeTextConfig:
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

        return HFQwen3_5MoeTextConfig(  # type: ignore[call-arg]
            architectures=["Qwen3_5MoeForCausalLM"],
            attention_bias=full_attention.bias,
            attention_dropout=0.0,
            # HF always applies the gate; the extra config.json field is metadata.
            attn_output_gate=True,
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
            mamba_ssm_dtype="float32",
            max_position_embeddings=262144,
            mlp_only_layers=[],
            moe_intermediate_size=full_feed_forward.experts.hidden_dim,
            num_attention_heads=full_attention.n_heads,
            num_experts=self.transformer.full_attention_block.num_experts,
            num_experts_per_tok=self.transformer.full_attention_block.top_k,
            num_hidden_layers=transformer.num_layers,
            num_key_value_heads=full_attention.n_kv_heads,
            output_router_logits=False,
            partial_rotary_factor=rope.partial_rotary_factor,
            rms_norm_eps=transformer.norm.eps,
            rope_parameters=cast(
                "RopeParameters",
                # Qwen accepts these model-specific keys, but the generic
                # Transformers RopeParameters type does not declare them.
                {
                    "mrope_interleaved": rope.mrope_interleaved,
                    "mrope_section": rope.mrope_section,
                    "partial_rotary_factor": rope.partial_rotary_factor,
                    "rope_theta": rope.theta,
                    "rope_type": "default",
                },
            ),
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

    def build_module(self) -> "Qwen35MoELanguageModel":
        return Qwen35MoELanguageModel(self)


class Qwen35MoELanguageModel(LanguageModel):
    config: Qwen35MoELanguageModelConfig

    def __init__(self, config: Qwen35MoELanguageModelConfig):
        super().__init__(config=config)

    transformer: Qwen35MoETransformer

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
class Qwen35MoEDebugLanguageModelConfig(Qwen35MoELanguageModelConfig):
    type: ClassVar = "Qwen3.5-MoE-debug"
    dim: int = 256
    num_token_embeddings: int = 248320
    transformer: Qwen35MoETransformerConfig = attrs.field(
        factory=lambda: Qwen35MoETransformerConfig(
            num_layers=6,
            full_attention_layers=[i for i in range(6) if (i + 1) % 3 == 0],
            full_attention_block=Qwen35MoEGQATransformerBlockConfig(
                num_experts=32,
                top_k=8,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=128),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=128
                    ),
                ),
                attention=Qwen35MoEGatedGroupedQueryAttentionConfig(
                    n_kv_heads=2,
                    n_heads=4,
                    head_dim=128,
                    rope=Qwen35MoEMRoPEConfig(partial_rotary_factor=0.5),
                ),
            ),
            linear_attention_block=Qwen35MoELinearTransformerBlockConfig(
                num_experts=32,
                top_k=8,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=128),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=128
                    ),
                ),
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
class Qwen35MoE35BA3BLanguageModelConfig(Qwen35MoELanguageModelConfig):
    type: ClassVar = "Qwen3.5-MoE-35B-A3B"
    dim: int = 2048
    num_token_embeddings: int = 248320
    transformer: Qwen35MoETransformerConfig = attrs.field(
        factory=lambda: Qwen35MoETransformerConfig(
            num_layers=40,
            full_attention_layers=[i for i in range(40) if (i + 1) % 4 == 0],
            full_attention_block=Qwen35MoEGQATransformerBlockConfig(
                num_experts=256,
                top_k=8,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=512),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=512
                    ),
                ),
                attention=Qwen35MoEGatedGroupedQueryAttentionConfig(
                    n_kv_heads=2,
                    n_heads=16,
                    head_dim=256,
                    rope=Qwen35MoEMRoPEConfig(partial_rotary_factor=0.25),
                ),
            ),
            linear_attention_block=Qwen35MoELinearTransformerBlockConfig(
                num_experts=256,
                top_k=8,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=512),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=512
                    ),
                ),
                attention=Qwen35GatedDeltaNetConfig(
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


@attrs.define(slots=False)
class Qwen35MoE122BA10BLanguageModelConfig(Qwen35MoELanguageModelConfig):
    type: ClassVar = "Qwen3.5-MoE-122B-A10B"
    dim: int = 3072
    num_token_embeddings: int = 248320
    transformer: Qwen35MoETransformerConfig = attrs.field(
        factory=lambda: Qwen35MoETransformerConfig(
            num_layers=48,
            full_attention_layers=[i for i in range(48) if (i + 1) % 4 == 0],
            full_attention_block=Qwen35MoEGQATransformerBlockConfig(
                num_experts=256,
                top_k=8,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=1024),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=1024
                    ),
                ),
                attention=Qwen35MoEGatedGroupedQueryAttentionConfig(
                    n_kv_heads=2,
                    n_heads=32,
                    head_dim=256,
                    rope=Qwen35MoEMRoPEConfig(partial_rotary_factor=0.25),
                ),
            ),
            linear_attention_block=Qwen35MoELinearTransformerBlockConfig(
                num_experts=256,
                top_k=8,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=1024),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=1024
                    ),
                ),
                attention=Qwen35GatedDeltaNetConfig(
                    num_k_heads=16,
                    num_v_heads=64,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen35MoE397BA17BLanguageModelConfig(Qwen35MoELanguageModelConfig):
    type: ClassVar = "Qwen3.5-MoE-397B-A17B"
    dim: int = 4096
    num_token_embeddings: int = 248320
    transformer: Qwen35MoETransformerConfig = attrs.field(
        factory=lambda: Qwen35MoETransformerConfig(
            num_layers=60,
            full_attention_layers=[i for i in range(60) if (i + 1) % 4 == 0],
            full_attention_block=Qwen35MoEGQATransformerBlockConfig(
                num_experts=512,
                top_k=10,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=1024),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=1024
                    ),
                ),
                attention=Qwen35MoEGatedGroupedQueryAttentionConfig(
                    n_kv_heads=2,
                    n_heads=32,
                    head_dim=256,
                    rope=Qwen35MoEMRoPEConfig(partial_rotary_factor=0.25),
                ),
            ),
            linear_attention_block=Qwen35MoELinearTransformerBlockConfig(
                num_experts=512,
                top_k=10,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=1024),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=1024
                    ),
                ),
                attention=Qwen35GatedDeltaNetConfig(
                    num_k_heads=16,
                    num_v_heads=64,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

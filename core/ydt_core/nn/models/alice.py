from typing import Any, ClassVar, Literal, Self

import attrs

from ydt_core.nn.models.hf.alice import AliceAIConfig as HFAliceAIConfig
from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
    hf_layer_types_to_ydt_full_attention_layers,
    ydt_full_attention_layers_to_hf_layer_types,
)
from ydt_core.nn.models.language_model import (
    LanguageModel,
    LanguageModelConfigBase,
    fill_transformer_defaults,
)
from ydt_core.nn.modules.attention.kda import (
    KimiGatedDeltaNet,
    KimiGatedDeltaNetConfigBase,
)
from ydt_core.nn.modules.attention.kda import (
    fill_o_norm_defaults as fill_kda_o_norm_defaults,
)
from ydt_core.nn.modules.block import (
    fill_attention_defaults,
    fill_sparse_feed_forward_defaults,
    validate_sparse_feed_forward,
)
from ydt_core.nn.modules.moe import fill_router_defaults
from ydt_core.nn.modules.moe.experts import MoESwiGLUConfig
from ydt_core.nn.modules.moe.router import ZLossConfig
from ydt_core.nn.modules.norm import require_uniform_norm_eps
from ydt_core.nn.modules.residual.attention import AttentionResidualConfig
from ydt_core.nn.modules.transformer import fill_sparse_block_defaults

from .qwen3_next import (
    Qwen3MoENextGatedGroupedQueryAttentionConfig,
    Qwen3MoENextGatedSharedExpertSwiGLUConfig,
    Qwen3MoENextGQATransformerBlockConfig,
    Qwen3MoENextLinearTransformerBlock,
    Qwen3MoENextLinearTransformerBlockConfig,
    Qwen3MoENextMoEConfig,
    Qwen3MoENextOutputRMSNormConfig,
    Qwen3MoENextRMSNormConfig,
    Qwen3MoENextRoPEConfig,
    Qwen3MoENextRouterConfig,
    Qwen3MoENextTransformerConfig,
)


@attrs.define(slots=False)
class AliceAIRouterConfig(Qwen3MoENextRouterConfig):
    gating: Literal["softmax", "sigmoid"] = "sigmoid"  # type: ignore[assignment]
    bias_correction: bool = False  # type: ignore[assignment]
    router_dtype: Literal["float32"] = "float32"


@attrs.define(slots=False)
class AliceAIMoEConfig(Qwen3MoENextMoEConfig):
    router: AliceAIRouterConfig = attrs.field(
        factory=AliceAIRouterConfig,
        converter=attrs.Converter(fill_router_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class AliceAIKimiGatedDeltaNetConfig(
    KimiGatedDeltaNetConfigBase["AliceAIKimiGatedDeltaNet"]
):
    bias: Literal[False] = False
    o_norm: Qwen3MoENextOutputRMSNormConfig = attrs.field(
        factory=Qwen3MoENextOutputRMSNormConfig,
        converter=attrs.Converter(fill_kda_o_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "AliceAIKimiGatedDeltaNet":
        return AliceAIKimiGatedDeltaNet(self)


class AliceAIKimiGatedDeltaNet(KimiGatedDeltaNet):
    config: AliceAIKimiGatedDeltaNetConfig


@attrs.define(slots=False)
class AliceAIGQATransformerBlockConfig(Qwen3MoENextGQATransformerBlockConfig):
    feed_forward: AliceAIMoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )


@attrs.define(slots=False)
class AliceAILinearTransformerBlockConfig(Qwen3MoENextLinearTransformerBlockConfig):
    attention: AliceAIKimiGatedDeltaNetConfig = attrs.field(  # type: ignore[assignment]
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: AliceAIMoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "AliceAILinearTransformerBlock":
        return AliceAILinearTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class AliceAILinearTransformerBlock(Qwen3MoENextLinearTransformerBlock):
    config: AliceAILinearTransformerBlockConfig
    attention: AliceAIKimiGatedDeltaNet  # type: ignore[assignment]


@attrs.define(slots=False)
class AliceAITransformerConfig(Qwen3MoENextTransformerConfig):
    full_attention_block: AliceAIGQATransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    linear_attention_block: AliceAILinearTransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class AliceAILanguageModelConfig(
    LanguageModelConfigBase["AliceAILanguageModel"],
    HFConfigConvertible[HFAliceAIConfig],
):
    type: ClassVar = "AliceAI"
    transformer: AliceAITransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: HFAliceAIConfig, /) -> Self:
        if hf_config.model_type != "alice_ai":
            raise ValueError("AliceAI HF config must have model_type='alice_ai'")
        check_common_hf_import_constraints(
            model_name="AliceAI",
            hidden_act=hf_config.hidden_act,
            attention_dropout=hf_config.attention_dropout,
            tie_word_embeddings=hf_config.tie_word_embeddings,
        )
        hf_config._validate_fields()
        if getattr(hf_config, "rope_scaling", None) is not None:
            raise ValueError("AliceAI HF conversion does not support scaled RoPE")
        full_attention_layers = hf_layer_types_to_ydt_full_attention_layers(
            hf_config.layer_types, num_layers=hf_config.num_hidden_layers
        )

        def make_norm() -> Qwen3MoENextRMSNormConfig:
            return Qwen3MoENextRMSNormConfig(eps=hf_config.rms_norm_eps)

        def make_feed_forward() -> AliceAIMoEConfig:
            return AliceAIMoEConfig(
                num_experts=hf_config.num_experts,
                top_k=hf_config.num_experts_per_tok,
                router=AliceAIRouterConfig(
                    gating="sigmoid",
                    bias_correction=hf_config.router_bias_correction,
                    bias_update_factor=0.0,
                ),
                experts=MoESwiGLUConfig(hidden_dim=hf_config.moe_intermediate_size),
                shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                    hidden_dim=hf_config.shared_expert_intermediate_size,
                ),
            )

        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            transformer=AliceAITransformerConfig(
                num_layers=hf_config.num_hidden_layers,
                full_attention_layers=full_attention_layers,
                residual=AttentionResidualConfig(
                    block_size=2 * hf_config.block_attn_res_block_size,
                    rms_norm_eps=hf_config.rms_norm_eps,
                    learnable_rms_norm=True,
                ),
                load_balancing_loss=None,
                z_loss=None,
                full_attention_block=AliceAIGQATransformerBlockConfig(
                    num_experts=hf_config.num_experts,
                    top_k=hf_config.num_experts_per_tok,
                    pre_attn_norm=make_norm(),
                    pre_ffn_norm=make_norm(),
                    feed_forward=make_feed_forward(),
                    attention=Qwen3MoENextGatedGroupedQueryAttentionConfig(
                        n_heads=hf_config.num_attention_heads,
                        n_kv_heads=hf_config.num_key_value_heads,
                        head_dim=hf_config.head_dim,
                        qk_norm=make_norm(),
                        rope=Qwen3MoENextRoPEConfig(
                            theta=hf_config.rope_theta,
                            partial_rotary_factor=hf_config.partial_rotary_factor,
                        ),
                    ),
                ),
                linear_attention_block=AliceAILinearTransformerBlockConfig(
                    num_experts=hf_config.num_experts,
                    top_k=hf_config.num_experts_per_tok,
                    pre_attn_norm=make_norm(),
                    pre_ffn_norm=make_norm(),
                    feed_forward=make_feed_forward(),
                    attention=AliceAIKimiGatedDeltaNetConfig(
                        num_k_heads=hf_config.linear_num_key_heads,
                        num_v_heads=hf_config.linear_num_value_heads,
                        head_k_dim=hf_config.linear_key_head_dim,
                        head_v_dim=hf_config.linear_value_head_dim,
                        conv_kernel_size=hf_config.linear_conv_kernel_dim,
                        allow_neg_eigval=hf_config.kda_allow_negative_eigenvalues,
                        o_norm=Qwen3MoENextOutputRMSNormConfig(
                            eps=hf_config.rms_norm_eps
                        ),
                    ),
                ),
                norm=make_norm(),
            ),
        )

    def to_hf_config(self) -> HFAliceAIConfig:
        transformer = self.transformer
        full_block = transformer.full_attention_block
        linear_block = transformer.linear_attention_block
        full_attention = full_block.attention
        linear_attention = linear_block.attention
        feed_forward = full_block.feed_forward
        residual = transformer.residual
        if not isinstance(residual, AttentionResidualConfig):
            raise ValueError("AliceAI HF conversion requires attention residuals")
        if residual.block_size % 2 or not residual.learnable_rms_norm:
            raise ValueError(
                "AliceAI HF conversion requires even residual block_size and learnable RMS norm"
            )
        require_uniform_norm_eps(
            (
                transformer.norm,
                full_block.pre_attn_norm,
                full_block.pre_ffn_norm,
                full_attention.qk_norm,
                linear_block.pre_attn_norm,
                linear_block.pre_ffn_norm,
                linear_attention.o_norm,
            ),
            model_name="AliceAI",
        )
        norm_eps = transformer.norm.eps
        if residual.rms_norm_eps != norm_eps:
            raise ValueError("AliceAI residual and model norm eps must match")
        if feed_forward != linear_block.feed_forward:
            raise ValueError(
                "AliceAI HF conversion requires the same MoE config in all blocks"
            )
        if feed_forward.router.gating != "sigmoid":
            raise ValueError("AliceAI HF conversion requires sigmoid routing")
        if any(
            (
                transformer.bias,
                full_attention.bias,
                full_attention.output_bias,
                linear_attention.bias,
                linear_attention.output_bias,
                feed_forward.bias,
                feed_forward.router.bias,
                feed_forward.shared_expert.bias,
            )
        ):
            raise ValueError("AliceAI HF conversion requires bias-free projections")
        if not feed_forward.shared_expert.shared_expert_gate:
            raise ValueError("AliceAI HF conversion requires a gated shared expert")
        if full_attention.rope.interleaved:
            raise ValueError("AliceAI HF conversion requires non-interleaved RoPE")
        return HFAliceAIConfig(
            architectures=["AliceAIForCausalLM"],
            auto_map={
                "AutoConfig": "configuration_alice_ai.AliceAIConfig",
                "AutoModelForCausalLM": "modeling_alice_ai.AliceAIForCausalLM",
            },
            vocab_size=self.num_token_embeddings,
            hidden_size=self.dim,
            initializer_range=self.base_init_std,
            num_hidden_layers=transformer.num_layers,
            layer_types=ydt_full_attention_layers_to_hf_layer_types(
                num_layers=transformer.num_layers,
                full_attention_layers=transformer.full_attention_layers,
            ),
            num_attention_heads=full_attention.n_heads,
            num_key_value_heads=full_attention.n_kv_heads,
            head_dim=full_attention.head_dim,
            linear_num_key_heads=linear_attention.num_k_heads,
            linear_num_value_heads=linear_attention.num_v_heads,
            linear_key_head_dim=linear_attention.head_k_dim,
            linear_value_head_dim=linear_attention.head_v_dim,
            linear_conv_kernel_dim=linear_attention.conv_kernel_size,
            num_experts=full_block.num_experts,
            num_experts_per_tok=full_block.top_k,
            moe_intermediate_size=feed_forward.experts.hidden_dim,
            shared_expert_intermediate_size=feed_forward.shared_expert.hidden_dim,
            block_attn_res_block_size=residual.block_size // 2,
            router_score_function=feed_forward.router.gating,
            router_bias_correction=feed_forward.router.bias_correction,
            kda_allow_negative_eigenvalues=linear_attention.allow_neg_eigval,
            rope_theta=full_attention.rope.theta,
            partial_rotary_factor=full_attention.rope.partial_rotary_factor,
            rms_norm_eps=norm_eps,
            mtp_num_hidden_layers=0,
        )

    def build_module(self) -> "AliceAILanguageModel":
        return AliceAILanguageModel(self)


class AliceAILanguageModel(LanguageModel):
    config: AliceAILanguageModelConfig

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
class AliceAI80BA3BLanguageModelConfig(AliceAILanguageModelConfig):
    type: ClassVar = "AliceAI-80B-A3B"
    dim: int = 2048
    num_token_embeddings: int = 129024
    transformer: AliceAITransformerConfig = attrs.field(
        factory=lambda: AliceAITransformerConfig(
            num_layers=48,
            # Four Transformer layers, each with attention and feed-forward.
            residual=AttentionResidualConfig(block_size=2 * 4),
            full_attention_layers=[i for i in range(48) if (i + 1) % 4 == 0],
            full_attention_block=AliceAIGQATransformerBlockConfig(
                num_experts=512,
                top_k=10,
                feed_forward=AliceAIMoEConfig(
                    experts=MoESwiGLUConfig(hidden_dim=512),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=512
                    ),
                ),
                attention=Qwen3MoENextGatedGroupedQueryAttentionConfig(
                    n_kv_heads=2,
                    n_heads=16,
                    head_dim=256,
                    rope=Qwen3MoENextRoPEConfig(theta=1_000_000.0),
                ),
            ),
            linear_attention_block=AliceAILinearTransformerBlockConfig(
                num_experts=512,
                top_k=10,
                feed_forward=AliceAIMoEConfig(
                    experts=MoESwiGLUConfig(hidden_dim=512),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=512
                    ),
                ),
                attention=AliceAIKimiGatedDeltaNetConfig(
                    num_k_heads=32,
                    num_v_heads=32,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                ),
            ),
            load_balancing_loss=None,
            z_loss=ZLossConfig(coef=5.0e-05),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class AliceAIDebugLanguageModelConfig(AliceAILanguageModelConfig):
    type: ClassVar = "AliceAI-debug"
    dim: int = 256
    num_token_embeddings: int = 129024
    transformer: AliceAITransformerConfig = attrs.field(
        factory=lambda: AliceAITransformerConfig(
            num_layers=8,
            # Two Transformer layers per AttnRes block, or four sublayers.
            residual=AttentionResidualConfig(block_size=4),
            full_attention_layers=[3, 7],
            full_attention_block=AliceAIGQATransformerBlockConfig(
                num_experts=32,
                top_k=2,
                feed_forward=AliceAIMoEConfig(
                    experts=MoESwiGLUConfig(hidden_dim=128),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=128
                    ),
                ),
                attention=Qwen3MoENextGatedGroupedQueryAttentionConfig(
                    n_kv_heads=1,
                    n_heads=4,
                    head_dim=256,
                    rope=Qwen3MoENextRoPEConfig(theta=1_000_000.0),
                ),
            ),
            linear_attention_block=AliceAILinearTransformerBlockConfig(
                num_experts=32,
                top_k=2,
                feed_forward=AliceAIMoEConfig(
                    experts=MoESwiGLUConfig(hidden_dim=128),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=128
                    ),
                ),
                attention=AliceAIKimiGatedDeltaNetConfig(
                    # Eight a_log_bias elements keep subsequent weights
                    # 16-byte aligned in YaFSDP's BF16 buffer.
                    num_k_heads=8,
                    num_v_heads=8,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                ),
            ),
            load_balancing_loss=None,
            z_loss=ZLossConfig(coef=5e-5),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

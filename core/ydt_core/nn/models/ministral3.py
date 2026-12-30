from typing import Any, ClassVar, Self

import attrs
from transformers import Ministral3Config

from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
)
from ydt_core.nn.modules.attention.gqa import GroupedQueryAttentionConfig
from ydt_core.nn.modules.block import DenseTransformerBlockConfig
from ydt_core.nn.modules.mlp import GatedLinearUnitConfig, SwiGLUConfig
from ydt_core.nn.modules.norm import RMSNormConfig
from ydt_core.nn.modules.residual.standard import StandardResidualConfig
from ydt_core.nn.modules.rope import YaRNRoPEConfig
from ydt_core.nn.modules.transformer import UniformBlockTransformerConfig

from .language_model import (
    LanguageModel,
    LanguageModelConfig,
    fill_transformer_defaults,
)


def ministral3_transformer_config() -> UniformBlockTransformerConfig:
    return UniformBlockTransformerConfig(
        num_layers=40,
        bias=False,
        norm=RMSNormConfig(eps=1e-5, casting_mode="llama"),
        block=DenseTransformerBlockConfig(
            pre_attn_norm=RMSNormConfig(eps=1e-5, casting_mode="llama"),
            pre_ffn_norm=RMSNormConfig(eps=1e-5, casting_mode="llama"),
            attention=GroupedQueryAttentionConfig(
                n_heads=32,
                n_kv_heads=8,
                head_dim=128,
                rope=YaRNRoPEConfig(
                    theta=1e9,
                    interleaved=False,
                    hf_compatible=True,
                    scale_factor=16.0,
                    original_max_pos_emb=16384,
                    disable_attention_scaling=True,
                ),
            ),
            feed_forward=SwiGLUConfig(hidden_dim=16384),
        ),
    )


def _transformer_from_hf(hf: Ministral3Config) -> UniformBlockTransformerConfig:
    check_common_hf_import_constraints(
        model_name="Ministral3",
        hidden_act=hf.hidden_act,
        attention_dropout=hf.attention_dropout,
        tie_word_embeddings=hf.tie_word_embeddings,
    )
    if hf.sliding_window is not None:
        raise ValueError("Ministral-3-14B requires full causal attention")
    rope: dict[str, Any] = dict(hf.rope_parameters or {})
    if rope.get("rope_type") != "yarn" or rope.get("partial_rotary_factor", 1.0) != 1.0:
        raise ValueError("Ministral-3-14B requires full-head YaRN")
    if (
        rope.get("mscale"),
        rope.get("mscale_all_dim"),
        rope.get("attention_factor", 1.0),
    ) != (1.0, 1.0, 1.0):
        raise ValueError("Ministral-3-14B requires unit YaRN scaling of cos/sin")

    return UniformBlockTransformerConfig(
        num_layers=hf.num_hidden_layers,
        bias=False,
        norm=RMSNormConfig(eps=hf.rms_norm_eps, casting_mode="llama"),
        block=DenseTransformerBlockConfig(
            pre_attn_norm=RMSNormConfig(eps=hf.rms_norm_eps, casting_mode="llama"),
            pre_ffn_norm=RMSNormConfig(eps=hf.rms_norm_eps, casting_mode="llama"),
            attention=GroupedQueryAttentionConfig(
                n_heads=hf.num_attention_heads,
                n_kv_heads=hf.num_key_value_heads,
                head_dim=hf.head_dim,
                rope=YaRNRoPEConfig(
                    hf_compatible=True,
                    disable_attention_scaling=True,
                    theta=rope["rope_theta"],
                    scale_factor=rope["factor"],
                    original_max_pos_emb=rope["original_max_position_embeddings"],
                    fast_rot_thresh=rope.get("beta_fast", 32.0),
                    slow_rot_thresh=rope.get("beta_slow", 1.0),
                    truncate=rope.get("truncate", True),
                ),
            ),
            feed_forward=SwiGLUConfig(hidden_dim=hf.intermediate_size),
        ),
    )


@attrs.define(slots=False)
class Ministral3LanguageModelConfig(
    LanguageModelConfig, HFConfigConvertible[Ministral3Config]
):
    type: ClassVar = "Ministral-3-14B"
    dim: int = 5120
    num_token_embeddings: int = 131072
    max_position_embeddings: int = 262144
    transformer: UniformBlockTransformerConfig = attrs.field(
        factory=ministral3_transformer_config,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: Ministral3Config, /) -> Self:
        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            max_position_embeddings=hf_config.max_position_embeddings,
            transformer=_transformer_from_hf(hf_config),
        )

    def validate_hf_compatibility(self) -> None:
        block = self.transformer.block
        if not isinstance(block, DenseTransformerBlockConfig) or not isinstance(
            block.feed_forward, SwiGLUConfig
        ):
            raise ValueError("Ministral-3-14B requires dense SwiGLU blocks")
        if (
            self.transformer.bias
            or block.bias
            or block.feed_forward.bias
            or block.feed_forward.glu != GatedLinearUnitConfig(activation_fn="SiLU")
        ):
            raise ValueError(
                "Ministral-3-14B requires unbiased decoder blocks with SwiGLU"
            )
        attention = block.attention
        if not isinstance(attention, GroupedQueryAttentionConfig) or not isinstance(
            attention.rope, YaRNRoPEConfig
        ):
            raise ValueError("Ministral-3-14B requires GQA with YaRN")
        if (
            attention.bias
            or attention.output_bias
            or not attention.causal
            or attention.sliding_window is not None
            or attention.gated
            or attention.qk_norm is not None
            or attention.mla is not None
            or attention.learnable_sinks
            or attention.attention_dropout
            or attention.softmax_scale is not None
        ):
            raise ValueError("Ministral-3-14B requires unbiased full causal GQA")
        rope = attention.rope
        if (
            not rope.hf_compatible
            or rope.interleaved
            or not rope.disable_attention_scaling
            or rope.rotary_dim != attention.head_dim
        ):
            raise ValueError("Ministral-3-14B requires HF-compatible full-head YaRN")
        final_norm = self.transformer.norm
        if (
            not isinstance(final_norm, RMSNormConfig)
            or final_norm.zero_centered
            or final_norm.casting_mode != "llama"
            or final_norm.dim != self.dim
            or block.pre_attn_norm != final_norm
            or block.pre_ffn_norm != final_norm
        ):
            raise ValueError(
                "Ministral-3-14B requires uniform RMSNorm with casting_mode='llama'"
            )
        if (
            self.transformer.residual != StandardResidualConfig()
            or block.residual != self.transformer.residual
            or block.residual_dropout is not None
            or block.engram is not None
            or self.transformer.engram_layers
            or self.logit_softcap is not None
        ):
            raise ValueError(
                "Ministral-3-14B requires standard residuals and unmodified logits"
            )
        if (
            self.transformer.dim != self.dim
            or self.transformer.num_token_embeddings != self.num_token_embeddings
            or self.transformer.tok_embeddings.num_embeddings
            != self.num_token_embeddings
            or self.transformer.tok_embeddings.embedding_dim != self.dim
            or block.dim != self.dim
            or block.feed_forward.dim != self.dim
            or attention.dim != self.dim
            or attention.kv_dim != self.dim
            or attention.out_dim != self.dim
        ):
            raise ValueError(
                "Ministral-3-14B requires consistent embedding and decoder dimensions"
            )

    def to_hf_config(self) -> Ministral3Config:
        self.validate_hf_compatibility()
        block = self.transformer.block
        assert isinstance(block, DenseTransformerBlockConfig)
        assert isinstance(block.feed_forward, SwiGLUConfig)
        attention = block.attention
        assert isinstance(attention, GroupedQueryAttentionConfig)
        rope = attention.rope
        assert isinstance(rope, YaRNRoPEConfig)
        assert isinstance(self.transformer.norm, RMSNormConfig)
        return Ministral3Config(
            architectures=["Ministral3ForCausalLM"],
            hidden_size=self.dim,
            vocab_size=self.num_token_embeddings,
            initializer_range=self.base_init_std,
            num_hidden_layers=self.transformer.num_layers,
            intermediate_size=block.feed_forward.hidden_dim,
            num_attention_heads=attention.n_heads,
            num_key_value_heads=attention.n_kv_heads,
            head_dim=attention.head_dim,
            rms_norm_eps=self.transformer.norm.eps,
            max_position_embeddings=self.max_position_embeddings,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": rope.theta,
                "factor": rope.scale_factor,
                "original_max_position_embeddings": rope.original_max_pos_emb,
                "beta_fast": rope.fast_rot_thresh,
                "beta_slow": rope.slow_rot_thresh,
                "truncate": rope.truncate,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                # Transformers always multiplies Q by the scale computed from this key.
                "llama_4_scaling_beta": 0.0,
            },
        )

    def build_module(self) -> "Ministral3LanguageModel":
        self.validate_hf_compatibility()
        return Ministral3LanguageModel(self)


class Ministral3LanguageModel(LanguageModel):
    config: Ministral3LanguageModelConfig

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        config = self.config.to_hf_config().to_dict()
        if dtype is not None:
            config["dtype"] = dtype
        config.update(bos_token_id=bos_token_id, eos_token_id=eos_token_id)
        return config

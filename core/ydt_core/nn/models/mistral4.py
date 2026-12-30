from typing import Any, ClassVar, Self

import attrs
from transformers import Mistral4Config

from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
)
from ydt_core.nn.modules.attention.gqa import GroupedQueryAttentionConfig
from ydt_core.nn.modules.attention.mla import MultiHeadLatentAttentionConfig
from ydt_core.nn.modules.block import (
    SparseTransformerBlockConfig,
    fill_sparse_feed_forward_defaults,
    validate_sparse_feed_forward,
)
from ydt_core.nn.modules.embedding import EmbeddingConfig
from ydt_core.nn.modules.mlp import GatedLinearUnitConfig
from ydt_core.nn.modules.moe import MoEConfig, fill_shared_expert_defaults
from ydt_core.nn.modules.moe.experts import (
    MoESwiGLUConfig,
    SharedExpertGatedMLP,
    SharedExpertSwiGLUConfig,
)
from ydt_core.nn.modules.norm import RMSNormConfig
from ydt_core.nn.modules.residual.standard import StandardResidualConfig
from ydt_core.nn.modules.rope import YaRNRoPEConfig
from ydt_core.nn.modules.transformer import (
    UniformBlockTransformerConfig,
    fill_block_defaults,
)

from .language_model import (
    LanguageModel,
    LanguageModelConfigBase,
    fill_transformer_defaults,
)

LATENT_NORM_EPS = 1e-6


@attrs.define(slots=False)
class Mistral4SharedExpertConfig(SharedExpertSwiGLUConfig):
    def build_module(self) -> "Mistral4SharedExpert":
        return Mistral4SharedExpert(self)


class Mistral4SharedExpert(SharedExpertGatedMLP):
    hf_prefix = "shared_experts."


@attrs.define(slots=False)
class Mistral4MoEConfig(MoEConfig):
    shared_expert: Mistral4SharedExpertConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_shared_expert_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=attrs.validators.instance_of(Mistral4SharedExpertConfig),
    )


@attrs.define(slots=False)
class Mistral4BlockConfig(SparseTransformerBlockConfig):
    feed_forward: Mistral4MoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )


@attrs.define(slots=False)
class Mistral4TransformerConfig(UniformBlockTransformerConfig):
    block: Mistral4BlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


def _transformer_from_hf(hf: Mistral4Config) -> Mistral4TransformerConfig:
    check_common_hf_import_constraints(
        model_name="Mistral4",
        hidden_act=hf.hidden_act,
        attention_dropout=hf.attention_dropout,
        tie_word_embeddings=hf.tie_word_embeddings,
    )
    required = {
        "first_k_dense_replace": 0,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": True,
        "attention_bias": False,
        "rope_interleave": True,
        "pretraining_tp": 1,
    }
    for name, value in required.items():
        if getattr(hf, name) != value:
            raise ValueError(f"Mistral4 requires {name}={value!r}")
    if hf.q_lora_rank is None or hf.n_shared_experts < 1:
        raise ValueError("Mistral4 requires query compression and shared experts")
    if hf.num_attention_heads != hf.num_key_value_heads:
        raise ValueError("Mistral4 requires equal query and KV head counts")
    if hf.num_experts_per_tok is None or hf.v_head_dim is None:
        raise ValueError("Mistral4 requires expert top-k and value head dimensions")
    rope: dict[str, Any] = dict(hf.rope_parameters or {})
    if rope.get("rope_type", rope.get("type")) != "yarn":
        raise ValueError("Mistral4 requires YaRN")
    if rope.get("mscale") != rope.get("mscale_all_dim") or not rope.get(
        "mscale_all_dim"
    ):
        raise ValueError("Mistral4 requires equal positive mscale and mscale_all_dim")
    if rope.get("attention_factor", 1.0) != 1.0 or not rope.get("truncate", True):
        raise ValueError(
            "Mistral4 requires unit rotary attention_factor and truncated YaRN bounds"
        )
    rotary_fraction = hf.qk_rope_head_dim / (hf.qk_nope_head_dim + hf.qk_rope_head_dim)
    if rope.get("partial_rotary_factor", rotary_fraction) != rotary_fraction:
        raise ValueError("Mistral4 partial_rotary_factor must match MLA dimensions")

    return Mistral4TransformerConfig(
        bias=False,
        tok_embeddings=EmbeddingConfig(),
        num_layers=hf.num_hidden_layers,
        norm=RMSNormConfig(eps=hf.rms_norm_eps),
        block=Mistral4BlockConfig(
            num_experts=hf.n_routed_experts,
            top_k=hf.num_experts_per_tok,
            pre_attn_norm=RMSNormConfig(eps=hf.rms_norm_eps),
            pre_ffn_norm=RMSNormConfig(eps=hf.rms_norm_eps),
            attention=GroupedQueryAttentionConfig(
                n_heads=hf.num_attention_heads,
                n_kv_heads=hf.num_key_value_heads,
                head_dim=hf.qk_nope_head_dim + hf.qk_rope_head_dim,
                mla=MultiHeadLatentAttentionConfig(
                    n_heads=hf.num_attention_heads,
                    q_lora_rank=hf.q_lora_rank,
                    kv_lora_rank=hf.kv_lora_rank,
                    qk_nope_head_dim=hf.qk_nope_head_dim,
                    qk_rope_head_dim=hf.qk_rope_head_dim,
                    v_head_dim=hf.v_head_dim,
                    norm_eps=LATENT_NORM_EPS,
                    mscale_all_dim=rope["mscale_all_dim"],
                    query_scaling_beta=rope["llama_4_scaling_beta"],
                    original_max_position_embeddings=rope[
                        "original_max_position_embeddings"
                    ],
                    rope=YaRNRoPEConfig(
                        hf_compatible=True,
                        interleaved=True,
                        theta=rope["rope_theta"],
                        scale_factor=rope["factor"],
                        original_max_pos_emb=rope["original_max_position_embeddings"],
                        fast_rot_thresh=rope["beta_fast"],
                        slow_rot_thresh=rope["beta_slow"],
                        disable_attention_scaling=True,
                    ),
                ),
            ),
            feed_forward=Mistral4MoEConfig(
                experts=MoESwiGLUConfig(hidden_dim=hf.moe_intermediate_size),
                shared_expert=Mistral4SharedExpertConfig(
                    hidden_dim=hf.moe_intermediate_size * hf.n_shared_experts,
                ),
            ),
        ),
    )


def mistral4_debug_hf_config() -> Mistral4Config:
    return Mistral4Config(
        hidden_size=32,
        vocab_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=64,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
    )


@attrs.define(slots=False)
class Mistral4LanguageModelConfig(
    LanguageModelConfigBase["Mistral4LanguageModel"],
    HFConfigConvertible[Mistral4Config],
):
    type: ClassVar = "Mistral4"
    max_position_embeddings: int = 1048576
    intermediate_size: int = 12288
    transformer: Mistral4TransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: Mistral4Config, /) -> Self:
        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            max_position_embeddings=hf_config.max_position_embeddings,
            intermediate_size=hf_config.intermediate_size,
            transformer=_transformer_from_hf(hf_config),
        )

    def validate_hf_compatibility(self) -> None:
        block = self.transformer.block
        if not isinstance(block, SparseTransformerBlockConfig):
            raise ValueError("Mistral4 requires sparse blocks")
        attention = block.attention
        if (
            not isinstance(attention, GroupedQueryAttentionConfig)
            or attention.mla is None
        ):
            raise ValueError("Mistral4 requires MLA")
        mla = attention.mla
        rope = mla.rope
        if (
            not isinstance(rope, YaRNRoPEConfig)
            or not rope.hf_compatible
            or not rope.truncate
        ):
            raise ValueError("Mistral4 requires HF-compatible YaRN")
        if (
            attention.bias
            or mla.bias
            or attention.output_bias
            or attention.gated
            or attention.qk_norm is not None
            or attention.sliding_window is not None
            or attention.learnable_sinks
            or not attention.causal
            or attention.n_heads != attention.n_kv_heads
        ):
            raise ValueError(
                "Mistral4 requires unbiased causal MLA without gates or QK norm"
            )
        if mla.norm_eps != LATENT_NORM_EPS:
            raise ValueError("Mistral4 latent RMSNorm requires eps=1e-6")
        if (
            not rope.interleaved
            or not rope.disable_attention_scaling
            or rope.original_max_pos_emb != mla.original_max_position_embeddings
            or mla.mscale_all_dim <= 0
        ):
            raise ValueError(
                "Mistral4 requires interleaved YaRN with consistent all-dimension scaling"
            )
        final_norm = self.transformer.norm
        if not isinstance(final_norm, RMSNormConfig):
            raise ValueError("Mistral4 requires uniform RMSNorm")
        norms = (final_norm, block.pre_attn_norm, block.pre_ffn_norm)
        if any(
            not isinstance(norm, RMSNormConfig)
            or norm.zero_centered
            or norm.eps != final_norm.eps
            for norm in norms
        ):
            raise ValueError("Mistral4 requires uniform RMSNorm")
        if not isinstance(self.transformer.residual, StandardResidualConfig):
            raise ValueError("Mistral4 requires standard residual connections")
        ffn = block.feed_forward
        if not isinstance(ffn.shared_expert, Mistral4SharedExpertConfig):
            raise ValueError("Mistral4 requires Mistral4SharedExpertConfig")
        if ffn.shared_expert.hidden_dim % ffn.experts.hidden_dim:
            raise ValueError("Mistral4 requires an integral shared expert count")
        if (
            ffn.bias
            or ffn.experts.bias
            or ffn.shared_expert.bias
            or ffn.router.bias
            or ffn.router.gating != "softmax"
            or ffn.router.bias_correction
            or ffn.shared_expert.shared_expert_gate
            or ffn.experts.glu != GatedLinearUnitConfig(activation_fn="SiLU")
            or ffn.shared_expert.glu != GatedLinearUnitConfig(activation_fn="SiLU")
        ):
            raise ValueError(
                "Mistral4 requires softmax routing and unbiased SwiGLU experts without shared gating"
            )

    def to_hf_config(self) -> Mistral4Config:
        self.validate_hf_compatibility()
        block = self.transformer.block
        assert isinstance(block, SparseTransformerBlockConfig)
        attention = block.attention
        assert isinstance(attention, GroupedQueryAttentionConfig)
        mla = attention.mla
        assert mla is not None and isinstance(mla.rope, YaRNRoPEConfig)
        rope = mla.rope
        final_norm = self.transformer.norm
        assert isinstance(final_norm, RMSNormConfig)
        ffn = block.feed_forward
        assert ffn.shared_expert is not None
        return Mistral4Config(
            architectures=["Mistral4ForCausalLM"],
            hidden_size=self.dim,
            vocab_size=self.num_token_embeddings,
            initializer_range=self.base_init_std,
            num_hidden_layers=self.transformer.num_layers,
            num_attention_heads=attention.n_heads,
            num_key_value_heads=attention.n_kv_heads,
            intermediate_size=self.intermediate_size,
            moe_intermediate_size=ffn.experts.hidden_dim,
            n_routed_experts=block.num_experts,
            n_shared_experts=ffn.shared_expert.hidden_dim // ffn.experts.hidden_dim,
            num_experts_per_tok=block.top_k,
            q_lora_rank=mla.q_lora_rank,
            kv_lora_rank=mla.kv_lora_rank,
            qk_nope_head_dim=mla.qk_nope_head_dim,
            qk_rope_head_dim=mla.qk_rope_head_dim,
            v_head_dim=mla.v_head_dim,
            rms_norm_eps=final_norm.eps,
            max_position_embeddings=self.max_position_embeddings,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": rope.theta,
                "factor": rope.scale_factor,
                "original_max_position_embeddings": rope.original_max_pos_emb,
                "beta_fast": rope.fast_rot_thresh,
                "beta_slow": rope.slow_rot_thresh,
                "mscale": mla.mscale_all_dim,
                "mscale_all_dim": mla.mscale_all_dim,
                "llama_4_scaling_beta": mla.query_scaling_beta,
            },
        )

    def build_module(self) -> "Mistral4LanguageModel":
        self.validate_hf_compatibility()
        return Mistral4LanguageModel(self)


class Mistral4LanguageModel(LanguageModel):
    config: Mistral4LanguageModelConfig

    def __init__(self, config: Mistral4LanguageModelConfig):
        super().__init__(config=config)

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        result = self.config.to_hf_config().to_dict()
        if dtype is not None:
            result["dtype"] = dtype
        result.update(bos_token_id=bos_token_id, eos_token_id=eos_token_id)
        return result


def _mistral4_transformer(*, debug: bool = False) -> Mistral4TransformerConfig:
    n_heads = 2 if debug else 32
    return Mistral4TransformerConfig(
        bias=False,
        tok_embeddings=EmbeddingConfig(),
        num_layers=2 if debug else 36,
        norm=RMSNormConfig(eps=1e-6),
        block=Mistral4BlockConfig(
            num_experts=4 if debug else 128,
            top_k=2 if debug else 4,
            pre_attn_norm=RMSNormConfig(eps=1e-6),
            pre_ffn_norm=RMSNormConfig(eps=1e-6),
            attention=GroupedQueryAttentionConfig(
                n_heads=n_heads,
                n_kv_heads=n_heads,
                head_dim=16 if debug else 128,
                mla=MultiHeadLatentAttentionConfig(
                    n_heads=n_heads,
                    q_lora_rank=16 if debug else 1024,
                    kv_lora_rank=8 if debug else 256,
                    qk_nope_head_dim=8 if debug else 64,
                    qk_rope_head_dim=8 if debug else 64,
                    v_head_dim=16 if debug else 128,
                    norm_eps=LATENT_NORM_EPS,
                    mscale_all_dim=1.0,
                    query_scaling_beta=0.1,
                    original_max_position_embeddings=8192,
                    rope=YaRNRoPEConfig(
                        hf_compatible=True,
                        interleaved=True,
                        theta=10000.0,
                        scale_factor=128.0,
                        original_max_pos_emb=8192,
                        fast_rot_thresh=32.0,
                        slow_rot_thresh=1.0,
                        disable_attention_scaling=True,
                    ),
                ),
            ),
            feed_forward=Mistral4MoEConfig(
                experts=MoESwiGLUConfig(hidden_dim=32 if debug else 2048),
                shared_expert=Mistral4SharedExpertConfig(
                    hidden_dim=32 if debug else 2048,
                ),
            ),
        ),
    )


@attrs.define(slots=False)
class MistralSmall4LanguageModelConfig(Mistral4LanguageModelConfig):
    type: ClassVar = "Mistral-Small-4"
    dim: int = 4096
    num_token_embeddings: int = 131072
    transformer: Mistral4TransformerConfig = attrs.field(
        factory=_mistral4_transformer,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Mistral4DebugLanguageModelConfig(Mistral4LanguageModelConfig):
    type: ClassVar = "Mistral4-debug"
    dim: int = 32
    num_token_embeddings: int = 128
    intermediate_size: int = 64
    transformer: Mistral4TransformerConfig = attrs.field(
        factory=lambda: _mistral4_transformer(debug=True),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

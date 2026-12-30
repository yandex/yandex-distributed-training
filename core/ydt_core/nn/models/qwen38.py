from collections.abc import Mapping
from typing import Any, ClassVar, Literal, Self

import attrs
import torch
import torch.nn.functional as F  # noqa: N812
from transformers.models.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpTextConfig as HFQwen4ExpTextConfig,
)

from ydt_core.conversion import Conversion, Fuse, HFConversionContext
from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
)
from ydt_core.nn.models.language_model import (
    LanguageModel,
    LanguageModelConfigBase,
    fill_transformer_defaults,
)
from ydt_core.nn.models.qwen3_next import (
    Qwen3MoENextGatedSharedExpertSwiGLUConfig,
    Qwen3MoENextMoEConfig,
    Qwen3MoENextRouterConfig,
)
from ydt_core.nn.modules.attention.gdn import (
    GatedDeltaNet,
    GatedDeltaNetConfigBase,
    NormGate,
    fill_o_norm_defaults,
)
from ydt_core.nn.modules.attention.sparse_attention.gqsa import (
    GroupedQuerySparseAttentionConfig,
)
from ydt_core.nn.modules.attention.sparse_attention.indexer import (
    LightningIndexer,
    LightningIndexerConfig,
)
from ydt_core.nn.modules.attention.sparse_attention.pooler import AvgPoolerConfig
from ydt_core.nn.modules.block import (
    SparseTransformerBlock,
    SparseTransformerBlockConfigBase,
    fill_attention_defaults,
    fill_sparse_feed_forward_defaults,
    validate_sparse_feed_forward,
)
from ydt_core.nn.modules.block import fill_norm_defaults as fill_block_norm_defaults
from ydt_core.nn.modules.moe.experts import MoESwiGLUConfig
from ydt_core.nn.modules.moe.router import LoadBalancingLossConfig
from ydt_core.nn.modules.n_grams.qwen.engram import QwenEngramConfig
from ydt_core.nn.modules.n_grams.qwen.ngram_embedding import QwenNGramEmbeddingConfig
from ydt_core.nn.modules.norm import (
    GroupedRMSNormConfig,
    NormConfigRegistry,
    RMSNormConfig,
)
from ydt_core.nn.modules.residual.gated import GatedResidualConfig
from ydt_core.nn.modules.rope import MRoPEConfig
from ydt_core.nn.modules.transformer import (
    HybridBlockTransformerConfigBase,
    Transformer,
    fill_sparse_block_defaults,
)

FULL_ATTENTION_LAYER_TYPES = (
    "full_attention",
    "qwen_sparse_attention",
    "indexed_attention",
)


def validate_qwen38_block_pair(
    config: "Qwen38QSATransformerConfig",
    _: "attrs.Attribute[Qwen38LinearTransformerBlockConfig]",
    linear_block: "Qwen38LinearTransformerBlockConfig",
) -> None:
    if config.full_attention_block.feed_forward != linear_block.feed_forward:
        raise ValueError("Qwen3.8 requires matching MoE configs in both block types")

    sparse_attention = config.full_attention_block.attention
    linear_attention = linear_block.attention
    qk_norm = sparse_attention.qk_norm
    assert qk_norm is not None
    output_norm = linear_attention.o_norm
    if qk_norm.eps != output_norm.eps or (
        isinstance(config.residual, GatedResidualConfig)
        and qk_norm.eps != config.residual.rms_norm_eps
    ):
        raise ValueError(
            "Qwen3.8 QSA, GDN, and gated residual norm epsilons must match"
        )


@attrs.define(slots=False)
class Qwen38QSAGatedDeltaNetConfig(GatedDeltaNetConfigBase["Qwen38QSAGatedDeltaNet"]):
    type: ClassVar = "Qwen3.8-GDN"
    o_norm: RMSNormConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_o_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    beta_in_fp32: bool = False
    output_gate_type: str = attrs.field(
        default="sigmoid", validator=attrs.validators.in_(("sigmoid", "silu"))
    )

    def build_module(self) -> "Qwen38QSAGatedDeltaNet":
        return Qwen38QSAGatedDeltaNet(self)


class Qwen38QSAGatedDeltaNet(GatedDeltaNet):
    def __init__(self, config: Qwen38QSAGatedDeltaNetConfig):
        super().__init__(config)
        self.norm_gate = NormGate(
            activation=torch.sigmoid
            if config.output_gate_type == "sigmoid"
            else F.silu,
            compute_in_fp32=True,
        )


@attrs.define(slots=False)
class Qwen38IndexerConfig(LightningIndexerConfig):
    def build_module(self) -> "Qwen38Indexer":
        return Qwen38Indexer(self)


class Qwen38Indexer(LightningIndexer):
    def _hf_projections(self, ctx: HFConversionContext) -> Conversion:
        head_dim = self.config.index_head_dim
        return Fuse(
            ctx.module(self.index_q_proj, "index_q_proj", "index_qk_proj"),
            ctx.module(self.index_k_proj, "index_k_proj", "index_qk_proj"),
            sizes=(self.config.n_index_heads * head_dim, head_dim),
        )


@attrs.define(slots=False)
class Qwen38SparseAttentionConfig(GroupedQuerySparseAttentionConfig):
    indexer: Qwen38IndexerConfig = attrs.field(kw_only=True)
    sparsity_regime: Literal["dense", "sparse"] = "sparse"


@attrs.define(slots=False)
class Qwen38LinearTransformerBlockConfig(
    SparseTransformerBlockConfigBase["SparseTransformerBlock"]
):
    pre_attn_norm: Literal[None] = None
    pre_ffn_norm: Literal[None] = None

    attention: Qwen38QSAGatedDeltaNetConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: Qwen3MoENextMoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self, *, block_index: int | None = None, engram_index: int | None = None
    ) -> SparseTransformerBlock:
        return SparseTransformerBlock(
            self, block_index=block_index, engram_index=engram_index
        )


@attrs.define(slots=False)
class Qwen38QSATransformerBlockConfig(
    SparseTransformerBlockConfigBase["SparseTransformerBlock"]
):
    pre_attn_norm: NormConfigRegistry | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        ),
    )
    pre_ffn_norm: NormConfigRegistry | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        ),
    )

    attention: Qwen38SparseAttentionConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: Qwen3MoENextMoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self, *, block_index: int | None = None, engram_index: int | None = None
    ) -> SparseTransformerBlock:
        return SparseTransformerBlock(
            self, block_index=block_index, engram_index=engram_index
        )


@attrs.define(slots=False)
class Qwen38QSATransformerConfig(
    HybridBlockTransformerConfigBase[
        Qwen38QSATransformerBlockConfig,
        Qwen38LinearTransformerBlockConfig,
        Transformer,
    ]
):
    bias: Literal[False] = False
    norm: Literal[None] = None
    residual: GatedResidualConfig = attrs.field(factory=GatedResidualConfig)

    def build_module(self) -> Transformer:
        return Transformer(self)

    full_attention_block: Qwen38QSATransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    linear_attention_block: Qwen38LinearTransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_qwen38_block_pair,
    )


def _convert_eos_token_id(value: int | list[int] | None) -> int | list[int] | None:
    if value is None or type(value) is int:
        return value
    if isinstance(value, list) and value and all(type(token) is int for token in value):
        return value.copy()
    raise ValueError(
        "eos_token_id must be an integer, a nonempty integer list, or None"
    )


def _ple_from_hf(config: Mapping[str, Any]) -> QwenEngramConfig:
    dim = config["hidden_size"]
    eps = config.get("rms_norm_eps", 1e-6)
    branches = config.get("hc_count", 4)
    eos = config["eos_token_id"]
    return QwenEngramConfig(
        hidden_size=dim,
        vocab_size=config["vocab_size"],
        num_branches=branches,
        backend="torch",
        hidden_states_norm=GroupedRMSNormConfig(eps=eps, zero_centered=True),
        key_norm=GroupedRMSNormConfig(eps=eps, zero_centered=True),
        output_norm=GroupedRMSNormConfig(eps=eps, zero_centered=True),
        conv_dilation=config.get("ngram_size", 3),
        conv_kernel_size=config.get("ple_conv_kernel_size", 4),
        n_gram_embedding=QwenNGramEmbeddingConfig(
            embedding_dim=config.get("ple_embed_dim", dim),
            num_embeddings=config["vocab_size"],
            eos_token_id=eos[0] if isinstance(eos, list) else eos,
            n_grams=config.get("ngram_size", 3),
            k_hashes=config.get("heads_per_ngram", 8),
            ngram_vocab_size_base=config.get("ngram_vocab_size_base", 20000000),
            make_ngram_vocab_size_divisible_by=config.get(
                "make_ngram_vocab_size_divisible_by", 128
            ),
            seed=config.get("seed", 1234),
            split_ngram_parts=config.get("split_ngram_parts", 1),
            backend="torch",
        ),
    )


@attrs.define(slots=False)
class Qwen38QSALanguageModelConfig(
    LanguageModelConfigBase["Qwen38QSALanguageModel"],
    HFConfigConvertible[HFQwen4ExpTextConfig],
):
    type: ClassVar = "Qwen3.8"
    transformer: Qwen38QSATransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    eos_token_id: int | list[int] | None = attrs.field(
        default=None, converter=_convert_eos_token_id
    )
    bos_token_id: int | None = None
    max_position_embeddings: int = 262144

    @classmethod
    def from_hf_config(cls, hf_config: Any, /) -> Self:
        config = hf_config if isinstance(hf_config, Mapping) else hf_config.to_dict()
        config = config.get("text_config", config)
        check_common_hf_import_constraints(
            model_name="Qwen3.8-Flash-Next",
            hidden_act=config.get("hidden_act", "silu"),
            attention_dropout=config.get("attention_dropout", 0.0),
            tie_word_embeddings=config.get("tie_word_embeddings", False),
        )
        if config.get("attention_bias", False):
            raise ValueError("Qwen3.8 requires bias-free attention")
        if not config.get("norm_topk_prob", True):
            raise ValueError("Qwen3.8 requires normalized expert routing weights")
        if config.get("indexer_kv_heads", 1) != 1:
            raise ValueError("Qwen3.8 requires one indexer KV head")
        if config["num_hidden_layers"] != len(config["layer_types"]):
            raise ValueError("num_hidden_layers must match layer_types")
        dim = config["hidden_size"]
        eps = config.get("rms_norm_eps", 1e-6)
        branches = config.get("hc_count", 4)
        rope_params = config["rope_parameters"]
        if rope_params.get("rope_type", "default") != "default" or not rope_params.get(
            "mrope_interleaved", True
        ):
            raise ValueError("Qwen3.8 requires default interleaved MRoPE")
        rotary_dim = int(config["head_dim"] * rope_params["partial_rotary_factor"])

        def rope(head_dim: int) -> MRoPEConfig:
            return MRoPEConfig(
                dim=head_dim,
                theta=rope_params["rope_theta"],
                partial_rotary_factor=rotary_dim / head_dim,
                mrope_section=rope_params["mrope_section"],
                mrope_interleaved=True,
            )

        residual = GatedResidualConfig(
            num_streams=branches,
            low_rank_dim=config.get("hc_lowrank", 320),
            rms_norm_eps=eps,
        )
        ple_layers = config.get("ple_layer_ids")
        if ple_layers is None:
            ple_layers = []
        if not isinstance(ple_layers, list) or any(
            type(index) is not int or not 1 < index <= config["num_hidden_layers"]
            for index in ple_layers
        ):
            raise ValueError(
                "ple_layer_ids must contain valid one-indexed layer IDs after the first layer"
            )
        ple_layers = sorted(set(ple_layers))
        if any(
            config["layer_types"][index - 1] != "linear_attention"
            for index in ple_layers
        ):
            raise ValueError("ple_layer_ids must refer to linear_attention layers")
        for layer_type in config["layer_types"]:
            if layer_type not in (*FULL_ATTENTION_LAYER_TYPES, "linear_attention"):
                raise ValueError(f"Unsupported Qwen3.8 layer type: {layer_type}")
        ratio = config["indexer_compress_ratio"]
        budget = config["indexer_budget"]
        assert ratio > 0 and budget > 0 and budget % ratio == 0, (
            "indexer_budget must be positive and divisible by indexer_compress_ratio"
        )
        sparse_attention = Qwen38SparseAttentionConfig(
            dim=dim,
            bias=False,
            n_heads=config["num_attention_heads"],
            n_kv_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"],
            gated=True,
            rope=rope(config["head_dim"]),
            qk_norm=RMSNormConfig(dim=config["head_dim"], eps=eps, zero_centered=True),
            indexer=Qwen38IndexerConfig(
                dim=dim,
                rope=rope(config["indexer_head_dim"]),
                n_index_heads=config["indexer_n_heads"],
                index_head_dim=config["indexer_head_dim"],
                top_k=budget // ratio,
                use_head_weights=False,
                pooler=AvgPoolerConfig(ratio=ratio),
                qk_norm=RMSNormConfig(eps=eps, zero_centered=True),
            ),
        )
        linear_attention = Qwen38QSAGatedDeltaNetConfig(
            output_gate_type=config.get("output_gate_type")
            or config.get("hidden_act")
            or "silu",
            dim=dim,
            bias=False,
            output_bias=False,
            num_k_heads=config["linear_num_key_heads"],
            num_v_heads=config["linear_num_value_heads"],
            head_k_dim=config["linear_key_head_dim"],
            head_v_dim=config["linear_value_head_dim"],
            conv_kernel_size=config["linear_conv_kernel_dim"],
            o_norm=RMSNormConfig(dim=config["linear_value_head_dim"], eps=eps),
        )
        ple = _ple_from_hf(config) if ple_layers else None
        feed_forward = Qwen3MoENextMoEConfig(
            dim=dim,
            bias=False,
            num_experts=config["num_experts"],
            top_k=config["num_experts_per_tok"],
            router=Qwen3MoENextRouterConfig(),
            experts=MoESwiGLUConfig(hidden_dim=config["moe_intermediate_size"]),
            shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                hidden_dim=config["shared_expert_intermediate_size"]
            ),
        )
        sparse_block = Qwen38QSATransformerBlockConfig(
            attention=sparse_attention,
            feed_forward=feed_forward,
            residual=residual,
            num_experts=config["num_experts"],
            top_k=config["num_experts_per_tok"],
        )
        linear_block = Qwen38LinearTransformerBlockConfig(
            attention=linear_attention,
            feed_forward=feed_forward,
            residual=residual,
            engram=ple,
            num_experts=config["num_experts"],
            top_k=config["num_experts_per_tok"],
        )
        return cls(
            dim=dim,
            base_init_std=config.get("initializer_range", 0.02),
            num_token_embeddings=config["vocab_size"],
            eos_token_id=config.get("eos_token_id"),
            bos_token_id=config.get("bos_token_id"),
            max_position_embeddings=config.get("max_position_embeddings", 262144),
            transformer=Qwen38QSATransformerConfig(
                dim=dim,
                bias=False,
                num_token_embeddings=config["vocab_size"],
                num_layers=config["num_hidden_layers"],
                full_attention_block=sparse_block,
                linear_attention_block=linear_block,
                full_attention_layers=[
                    index
                    for index, layer_type in enumerate(config["layer_types"])
                    if layer_type in FULL_ATTENTION_LAYER_TYPES
                ],
                engram_layers=[index - 1 for index in ple_layers],
                residual=residual,
                load_balancing_loss=(
                    LoadBalancingLossConfig(coef=config["router_aux_loss_coef"])
                    if config.get("router_aux_loss_coef")
                    else None
                ),
            ),
        )

    def build_module(self) -> "Qwen38QSALanguageModel":
        return Qwen38QSALanguageModel(self)

    def to_hf_config(self) -> HFQwen4ExpTextConfig:
        transformer = self.transformer
        full = transformer.full_attention_block.attention
        linear = transformer.linear_attention_block.attention
        moe = transformer.blocks[0].feed_forward
        assert moe.shared_expert is not None
        indexer = full.indexer
        rope = full.rope
        assert isinstance(rope, MRoPEConfig)
        result: dict[str, Any] = {
            "architectures": ["Qwen4ExpForCausalLM"],
            "model_type": "qwen4_exp_text",
            "hidden_size": self.dim,
            "initializer_range": self.base_init_std,
            "vocab_size": self.num_token_embeddings,
            "max_position_embeddings": self.max_position_embeddings,
            "num_hidden_layers": len(transformer.blocks),
            "layer_types": [
                "full_attention"
                if isinstance(layer.attention, GroupedQuerySparseAttentionConfig)
                else "linear_attention"
                for layer in transformer.blocks
            ],
            "num_attention_heads": full.n_heads,
            "num_key_value_heads": full.n_kv_heads,
            "head_dim": full.head_dim,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "hidden_act": "silu",
            "linear_num_key_heads": linear.num_k_heads,
            "linear_num_value_heads": linear.num_v_heads,
            "linear_key_head_dim": linear.head_k_dim,
            "linear_value_head_dim": linear.head_v_dim,
            "linear_conv_kernel_dim": linear.conv_kernel_size,
            "output_gate_type": linear.output_gate_type,
            "num_experts": moe.num_experts,
            "num_experts_per_tok": moe.top_k,
            "moe_intermediate_size": moe.experts.hidden_dim,
            "shared_expert_intermediate_size": moe.shared_expert.hidden_dim,
            "norm_topk_prob": True,
            "router_aux_loss_coef": transformer.load_balancing_loss.coef
            if transformer.load_balancing_loss is not None
            else 0.0,
            "hc_count": transformer.residual.num_streams,
            "hc_lowrank": transformer.residual.low_rank_dim,
            "rms_norm_eps": transformer.residual.rms_norm_eps,
            "indexer_n_heads": indexer.n_index_heads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": indexer.index_head_dim,
            "indexer_budget": indexer.top_k * indexer.compression_ratio,
            "indexer_compress_ratio": indexer.compression_ratio,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": rope.theta,
                "partial_rotary_factor": rope.partial_rotary_factor,
                "mrope_interleaved": True,
                "mrope_section": rope.mrope_section,
            },
            "ple_layer_ids": [index + 1 for index in transformer.engram_layers],
            "eos_token_id": self.eos_token_id,
            "bos_token_id": self.bos_token_id,
            "tie_word_embeddings": False,
            "use_cache": False,
        }
        ple = next(
            (layer.engram for layer in transformer.blocks if layer.engram is not None),
            None,
        )
        if ple is not None:
            if not isinstance(ple, QwenEngramConfig):
                raise ValueError("Qwen38 HF export requires QwenEngramConfig")
            result.update(
                ple_embed_dim=ple.n_gram_embedding.embedding_dim,
                ple_conv_kernel_size=ple.conv_kernel_size,
                ngram_size=ple.n_gram_embedding.n_grams,
                heads_per_ngram=ple.n_gram_embedding.k_hashes,
                ngram_vocab_size_base=ple.n_gram_embedding.ngram_vocab_size_base,
                make_ngram_vocab_size_divisible_by=ple.n_gram_embedding.make_ngram_vocab_size_divisible_by,
                seed=ple.n_gram_embedding.seed,
                split_ngram_parts=ple.n_gram_embedding.split_ngram_parts,
            )
        return HFQwen4ExpTextConfig(**result)


class Qwen38QSALanguageModel(LanguageModel):
    config: Qwen38QSALanguageModelConfig
    transformer: Transformer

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
        if eos_token_id is not None:
            result["eos_token_id"] = eos_token_id
        if bos_token_id is not None:
            result["bos_token_id"] = bos_token_id
        return result


@attrs.define(slots=False)
class Qwen38QSADebugLanguageModelConfig(Qwen38QSALanguageModelConfig):
    type: ClassVar = "Qwen3.8-debug"
    dim: int = 64
    num_token_embeddings: int = 128
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = attrs.field(
        default=1, converter=_convert_eos_token_id
    )
    transformer: Qwen38QSATransformerConfig = attrs.field(
        factory=lambda: Qwen38QSATransformerConfig(
            num_layers=4,
            engram_layers=[1],
            full_attention_layers=list(range(3, 4, 4)),
            residual=GatedResidualConfig(
                num_streams=4, low_rank_dim=8, rms_norm_eps=1e-6
            ),
            load_balancing_loss=None,
            full_attention_block=Qwen38QSATransformerBlockConfig(
                num_experts=4,
                top_k=2,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=32),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=32
                    ),
                ),
                attention=Qwen38SparseAttentionConfig(
                    dim=64,
                    bias=False,
                    n_heads=4,
                    n_kv_heads=2,
                    head_dim=32,
                    gated=True,
                    qk_norm=RMSNormConfig(eps=1e-6, zero_centered=True),
                    rope=MRoPEConfig(
                        theta=10_000_000,
                        partial_rotary_factor=0.25,
                        mrope_section=[2, 1, 1],
                        mrope_interleaved=True,
                    ),
                    indexer=Qwen38IndexerConfig(
                        dim=64,
                        n_index_heads=4,
                        index_head_dim=16,
                        top_k=2,
                        use_head_weights=False,
                        pooler=AvgPoolerConfig(ratio=2),
                        qk_norm=RMSNormConfig(eps=1e-6, zero_centered=True),
                        rope=MRoPEConfig(
                            theta=10_000_000,
                            dim=16,
                            partial_rotary_factor=0.5,
                            mrope_section=[2, 1, 1],
                            mrope_interleaved=True,
                        ),
                    ),
                ),
            ),
            linear_attention_block=Qwen38LinearTransformerBlockConfig(
                num_experts=4,
                top_k=2,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=32),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=32
                    ),
                ),
                attention=Qwen38QSAGatedDeltaNetConfig(
                    num_k_heads=2,
                    num_v_heads=4,
                    head_k_dim=16,
                    head_v_dim=16,
                    conv_kernel_size=4,
                    output_gate_type="sigmoid",
                    o_norm=RMSNormConfig(eps=1e-6),
                ),
                engram=QwenEngramConfig(
                    num_branches=4,
                    backend="torch",
                    conv_dilation=3,
                    conv_kernel_size=4,
                    hidden_states_norm=GroupedRMSNormConfig(
                        eps=1e-6, zero_centered=True
                    ),
                    key_norm=GroupedRMSNormConfig(eps=1e-6, zero_centered=True),
                    output_norm=GroupedRMSNormConfig(eps=1e-6, zero_centered=True),
                    n_gram_embedding=QwenNGramEmbeddingConfig(
                        embedding_dim=64,
                        eos_token_id=1,
                        n_grams=3,
                        k_hashes=2,
                        ngram_vocab_size_base=17,
                        make_ngram_vocab_size_divisible_by=8,
                        seed=1234,
                        split_ngram_parts=1,
                        backend="torch",
                    ),
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen38QSAFlashNextLanguageModelConfig(Qwen38QSALanguageModelConfig):
    type: ClassVar = "Qwen3.8-Flash-Next-QSA"
    dim: int = 2560
    num_token_embeddings: int = 248320
    bos_token_id: int | None = 248044
    eos_token_id: int | list[int] | None = attrs.field(
        default=248044, converter=_convert_eos_token_id
    )
    transformer: Qwen38QSATransformerConfig = attrs.field(
        factory=lambda: Qwen38QSATransformerConfig(
            num_layers=48,
            engram_layers=[1],
            full_attention_layers=list(range(3, 48, 4)),
            residual=GatedResidualConfig(
                num_streams=4, low_rank_dim=320, rms_norm_eps=1e-6
            ),
            load_balancing_loss=LoadBalancingLossConfig(coef=0.001),
            full_attention_block=Qwen38QSATransformerBlockConfig(
                num_experts=512,
                top_k=10,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=640),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=640
                    ),
                ),
                attention=Qwen38SparseAttentionConfig(
                    dim=2560,
                    bias=False,
                    n_heads=24,
                    n_kv_heads=2,
                    head_dim=256,
                    gated=True,
                    qk_norm=RMSNormConfig(eps=1e-6, zero_centered=True),
                    rope=MRoPEConfig(
                        theta=10_000_000,
                        partial_rotary_factor=0.25,
                        mrope_section=[11, 11, 10],
                        mrope_interleaved=True,
                    ),
                    indexer=Qwen38IndexerConfig(
                        dim=2560,
                        n_index_heads=4,
                        index_head_dim=128,
                        top_k=512,
                        use_head_weights=False,
                        pooler=AvgPoolerConfig(ratio=4),
                        qk_norm=RMSNormConfig(eps=1e-6, zero_centered=True),
                        rope=MRoPEConfig(
                            theta=10_000_000,
                            dim=128,
                            partial_rotary_factor=0.5,
                            mrope_section=[11, 11, 10],
                            mrope_interleaved=True,
                        ),
                    ),
                ),
            ),
            linear_attention_block=Qwen38LinearTransformerBlockConfig(
                num_experts=512,
                top_k=10,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=640),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=640
                    ),
                ),
                attention=Qwen38QSAGatedDeltaNetConfig(
                    num_k_heads=16,
                    num_v_heads=48,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                    output_gate_type="sigmoid",
                    o_norm=RMSNormConfig(eps=1e-6),
                ),
                engram=QwenEngramConfig(
                    num_branches=4,
                    backend="torch",
                    conv_dilation=3,
                    conv_kernel_size=4,
                    hidden_states_norm=GroupedRMSNormConfig(
                        eps=1e-6, zero_centered=True
                    ),
                    key_norm=GroupedRMSNormConfig(eps=1e-6, zero_centered=True),
                    output_norm=GroupedRMSNormConfig(eps=1e-6, zero_centered=True),
                    n_gram_embedding=QwenNGramEmbeddingConfig(
                        embedding_dim=2560,
                        eos_token_id=248044,
                        n_grams=3,
                        k_hashes=8,
                        ngram_vocab_size_base=20000000,
                        make_ngram_vocab_size_divisible_by=128,
                        seed=1234,
                        split_ngram_parts=128,
                        backend="torch",
                    ),
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

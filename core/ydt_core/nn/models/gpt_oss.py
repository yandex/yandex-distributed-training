import math
from collections.abc import Iterable
from typing import Any, ClassVar, Literal, Self

import attrs
import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.distributed.tensor import DTensor
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from ya_fsdp import RaggedShardDTensor

from ydt_core.conversion import (
    CanonicalConversionContext,
    Combine,
    Conversion,
    Custom,
    HFConversionContext,
    State,
)
from ydt_core.fp8 import Float8Config
from ydt_core.fp8.fsdp_utils import WeightWithDynamicFloat8CastTensor, get_global_offset
from ydt_core.fp8.permute import aligned_permute, aligned_unpermute
from ydt_core.fp8.swiglu import TMA_ALIGN, moe_swiglu
from ydt_core.fp8.tensor import WEIGHT_QUANT_SIZE, FP8BlockwiseTensor
from ydt_core.hf_format import HFFormat
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
)
from ydt_core.nn.models.language_model import (
    LanguageModel,
    LanguageModelConfigBase,
    fill_transformer_defaults,
)
from ydt_core.nn.modules.attention.gqa import (
    GroupedQueryAttentionConfig,
    fill_rope_defaults,
)
from ydt_core.nn.modules.attention.mask import AttentionMaskConfigRegistry
from ydt_core.nn.modules.block import (
    SparseTransformerBlock,
    SparseTransformerBlockConfigBase,
    fill_attention_defaults,
    fill_sparse_feed_forward_defaults,
    validate_sparse_feed_forward,
)
from ydt_core.nn.modules.block import fill_norm_defaults as fill_block_norm_defaults
from ydt_core.nn.modules.mlp import GatedLinearUnitConfig
from ydt_core.nn.modules.moe import (
    MoE,
    MoEConfig,
    fill_experts_defaults,
    fill_router_defaults,
)
from ydt_core.nn.modules.moe.experts import (
    FP8ForwardImpl,
    MoEMLP,
    MoEMLPConfig,
    MoESwiGLUConfig,
    _fp8_quantize_activations,
)
from ydt_core.nn.modules.moe.router import LoadBalancingLossConfig, TopKRouterConfig
from ydt_core.nn.modules.norm import RMSNormConfig, require_uniform_norm_eps
from ydt_core.nn.modules.rope import YaRNRoPEConfig
from ydt_core.nn.modules.transformer import (
    HybridBlockTransformerConfigBase,
    Transformer,
    fill_sparse_block_defaults,
)
from ydt_core.nn.modules.transformer import (
    fill_norm_defaults as fill_transformer_norm_defaults,
)


@attrs.define(slots=False)
class GPTOSSExpertsConfig(MoESwiGLUConfig):
    bias: bool = True
    glu: GatedLinearUnitConfig = attrs.field(
        factory=lambda: GatedLinearUnitConfig(
            activation_fn="GPT-OSS-SiLU",
            activated_clip_max=7.0,
            linear_clip_min=-7.0,
            linear_clip_max=7.0,
            linear_offset=1.0,
        ),
        kw_only=True,
        validator=attrs.validators.instance_of(GatedLinearUnitConfig),
    )

    def build_module(self) -> "GPTOSSExperts":
        return GPTOSSExperts(self)


class GPTOSSExperts(MoEMLP):
    def apply_float8(self, config: Float8Config) -> None:
        if self.config.glu != GatedLinearUnitConfig(
            activation_fn="GPT-OSS-SiLU",
            activated_clip_max=7.0,
            linear_clip_min=-7.0,
            linear_clip_max=7.0,
            linear_offset=1.0,
        ):
            super().apply_float8(config)
            return
        self._fp8_quant_all_gather = config.quant_all_gather
        self.forward_impl = GPTOSSFP8ForwardImpl(
            self.config, quant_all_gather=config.quant_all_gather
        )
        weights = self.forward_impl.convert_state_dict_from_canonical(
            {
                "up_proj": self.up_proj.data,
                "gate_proj": self.gate_proj.data,
                "down_proj": self.down_proj.data,
            }
        )
        for name, tensor in weights.items():
            weight = tensor.contiguous()
            projection = (
                WeightWithDynamicFloat8CastTensor(
                    weight, block_size=WEIGHT_QUANT_SIZE, dtype=torch.float8_e4m3fn
                )
                if config.quant_all_gather
                else weight
            )
            setattr(
                self,
                name,
                nn.Parameter(
                    projection, requires_grad=getattr(self, name).requires_grad
                ),
            )

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        def from_hf(state_dict: State) -> State:
            converted = {}
            if "gate_up_proj" in state_dict:
                converted["up_proj"] = state_dict["gate_up_proj"][..., ::2]
                converted["gate_proj"] = state_dict["gate_up_proj"][..., 1::2]
            if "down_proj" in state_dict:
                converted["down_proj"] = state_dict["down_proj"]
            if self.config.bias:
                if "gate_up_proj_bias" in state_dict:
                    converted["up_proj_bias"] = state_dict["gate_up_proj_bias"][
                        ..., ::2
                    ]
                    converted["gate_proj_bias"] = state_dict["gate_up_proj_bias"][
                        ..., 1::2
                    ]
                if "down_proj_bias" in state_dict:
                    converted["down_proj_bias"] = state_dict["down_proj_bias"]
            return converted

        def to_hf(state_dict: State) -> State:
            converted = {}
            if "up_proj" in state_dict and "gate_proj" in state_dict:
                gate_up = torch.stack(
                    (state_dict["up_proj"], state_dict["gate_proj"]), dim=-1
                ).flatten(-2)
                converted["gate_up_proj"] = gate_up
                if not self.config.bias:
                    converted["gate_up_proj_bias"] = gate_up.new_zeros(
                        gate_up.size(0), gate_up.size(-1)
                    )
            if "down_proj" in state_dict:
                down = state_dict["down_proj"]
                converted["down_proj"] = down
                if not self.config.bias:
                    converted["down_proj_bias"] = down.new_zeros(
                        down.size(0), down.size(-1)
                    )
            if self.config.bias:
                if "up_proj_bias" in state_dict and "gate_proj_bias" in state_dict:
                    converted["gate_up_proj_bias"] = torch.stack(
                        (state_dict["up_proj_bias"], state_dict["gate_proj_bias"]),
                        dim=-1,
                    ).flatten(-2)
                if "down_proj_bias" in state_dict:
                    converted["down_proj_bias"] = state_dict["down_proj_bias"]
            return converted

        dims = {
            "gate_up_proj": 2,
            "gate_up_proj_bias": 1,
            "down_proj": 1,
            "down_proj_bias": 1,
        }
        return Custom(
            sources=tuple(self.canonical_fqns),
            targets=tuple(dims),
            forward_fn=to_hf,
            backward_fn=from_hf,
            ctx=ctx,
            dims=dims,
        )


class GPTOSSFP8ForwardImpl(FP8ForwardImpl):
    def __init__(self, config: MoEMLPConfig, *, quant_all_gather: bool) -> None:
        from ydt_core.fp8._gpt_oss_swiglu import (  # noqa: PLC0415
            GPTOSSSwiGLU,
            gpt_oss_down_bias,
        )

        self.activation = GPTOSSSwiGLU
        self.down_bias = gpt_oss_down_bias
        self.weight_shapes = (
            {
                "up_proj": (config.hidden_dim, config.dim),
                "gate_proj": (config.hidden_dim, config.dim),
                "down_proj": (config.dim, config.hidden_dim),
            }
            if quant_all_gather
            else {}
        )

    def reset_parameters(self, module: MoEMLP) -> None:
        super().reset_parameters(module)
        # Initialization runs after YaFSDP sharding. Padded lanes must stay zero
        # so they neither affect quantization scales nor become extra neurons.
        for name, (rows, cols) in self.weight_shapes.items():
            weight = getattr(module, name)
            if isinstance(weight, RaggedShardDTensor):
                offset = get_global_offset(weight)
                local = weight.to_local().view(-1)
                for start in range(0, local.numel(), 1 << 20):
                    end = min(start + (1 << 20), local.numel())
                    indices = torch.arange(
                        offset + start, offset + end, device=local.device
                    )
                    padding = (indices % weight.shape[-1] >= cols) | (
                        indices // weight.shape[-1] % weight.shape[-2] >= rows
                    )
                    local[start:end].masked_fill_(padding, 0)
            else:
                weight[..., rows:, :].zero_()
                weight[..., :, cols:].zero_()

    def canonical_conversion(self, ctx: CanonicalConversionContext) -> Conversion:
        if not self.weight_shapes:
            return super().canonical_conversion(ctx)

        def weight(name: str, rows: int, cols: int) -> Conversion:
            return ctx.tensor(
                name,
                forward_fn=lambda t: t[..., :rows, :cols].mT,
                backward_fn=lambda t: functional.pad(
                    t.mT, (0, -cols % 128, 0, -rows % 128)
                ),
                shard_dim=1 if name == "down_proj" else 2,
            )

        return Combine(
            *(weight(name, *shape) for name, shape in self.weight_shapes.items())
        )

    def prepare_input(
        self,
        x: torch.Tensor | FP8BlockwiseTensor,
    ) -> torch.Tensor | FP8BlockwiseTensor:
        # Pad internally after the router/dispatcher shape contracts.
        return x

    def __call__(
        self,
        module: MoEMLP,
        x: torch.Tensor | FP8BlockwiseTensor,
        top_k_expert_scores: torch.Tensor,
        top_k_expert_indices: torch.Tensor | None,
        num_tokens_per_expert: torch.Tensor,
        up_proj: torch.Tensor,
        gate_proj: torch.Tensor,
        down_proj: torch.Tensor,
        token_drop_threshold: int | None = None,
    ) -> torch.Tensor:
        if top_k_expert_indices is None:
            raise ValueError(
                "GPT-OSS FP8 requires an all-gather token dispatcher for EP"
            )
        if isinstance(x, FP8BlockwiseTensor):
            raise TypeError("GPT-OSS FP8 expects unquantized dispatcher input")
        dim, hidden = module.config.dim, module.config.hidden_dim
        dim_padding, hidden_padding = -dim % 128, -hidden % 128
        x = _fp8_quantize_activations(functional.pad(x, (0, dim_padding)))
        if not module._fp8_quant_all_gather:
            up_proj = functional.pad(up_proj, (0, dim_padding, 0, hidden_padding))
            gate_proj = functional.pad(gate_proj, (0, dim_padding, 0, hidden_padding))
            down_proj = functional.pad(down_proj, (0, hidden_padding, 0, dim_padding))
        aligned_counts = (
            (num_tokens_per_expert + TMA_ALIGN - 1) // TMA_ALIGN
        ) * TMA_ALIGN
        x, inverse, expert_ids, probabilities = aligned_permute(
            x,
            top_k_expert_indices,
            num_tokens_per_expert,
            TMA_ALIGN,
            token_drop_threshold,
            aligned_num_tokens_per_expert=aligned_counts,
            top_k_expert_scores=top_k_expert_scores,
        )
        assert probabilities is not None
        biases = []
        for bias, padding in (
            (module.up_proj_bias, hidden_padding),
            (module.gate_proj_bias, hidden_padding),
            (module.down_proj_bias, dim_padding),
        ):
            local_bias = bias.to_local() if isinstance(bias, DTensor) else bias
            biases.append(
                functional.pad(local_bias, (0, padding))
                if local_bias is not None
                else None
            )
        output = moe_swiglu(
            x,
            up_proj,
            gate_proj,
            down_proj,
            probabilities,
            num_tokens_per_expert,
            expert_ids,
            aligned_counts,
            activation=self.activation,
            activation_parameters=(biases[0], biases[1]),
        )
        if biases[2] is not None:
            output = self.down_bias(
                output, probabilities, biases[2], expert_ids, aligned_counts
            )
        output = aligned_unpermute(output, inverse)
        output = output[:, :dim].contiguous()
        module.save_activation_stat("unpermute_out", output, ReduceOp.ABSMAX)
        return output


@attrs.define(slots=False)
class GPTOSSMoEConfig(MoEConfig):
    bias: bool = True
    router: TopKRouterConfig = attrs.field(
        factory=lambda: TopKRouterConfig(router_dtype="float32"),
        converter=attrs.Converter(fill_router_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    experts: GPTOSSExpertsConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_experts_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    shared_expert: None = None

    def build_module(self) -> "GPTOSSMoE":
        return GPTOSSMoE(self)


class GPTOSSMoE(MoE):
    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return super().convert_state_dict_from_hf(
            {
                key.replace("router.", "gate.", 1)
                if key.startswith("router.")
                else key: value
                for key, value in state_dict.items()
            },
            hf_format=hf_format,
        )

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            key.replace("gate.", "router.", 1)
            if key.startswith("gate.")
            else key: value
            for key, value in super()
            .convert_state_dict_to_hf(state_dict, hf_format=hf_format)
            .items()
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            key.replace("gate.", "router.", 1) if key.startswith("gate.") else key
            for key in super().hf_fqns(hf_format=hf_format)
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            key.replace("gate.", "router.", 1) if key.startswith("gate.") else key: dim
            for key, dim in super()
            .hf_fqn_to_shard_dim_mapping(hf_format=hf_format)
            .items()
        }


@attrs.define(slots=False)
class GPTOSSRMSNormConfig(RMSNormConfig):
    eps: float = 1e-5
    zero_centered: Literal[False] = False


@attrs.define(slots=False)
class GPTOSSAttentionConfig(GroupedQueryAttentionConfig):
    n_heads: int = 64
    n_kv_heads: int = 8
    head_dim: int = 64
    bias: bool = True
    output_bias: bool = True
    learnable_sinks: bool = True
    rope: YaRNRoPEConfig = attrs.field(
        factory=lambda: YaRNRoPEConfig(
            theta=150000.0,
            scale_factor=32.0,
            original_max_pos_emb=4096,
            truncate=False,
        ),
        converter=attrs.Converter(fill_rope_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class GPTOSSTransformerBlockConfig(
    SparseTransformerBlockConfigBase["SparseTransformerBlock"]
):
    pre_attn_norm: GPTOSSRMSNormConfig = attrs.field(
        factory=GPTOSSRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: GPTOSSAttentionConfig = attrs.field(
        factory=GPTOSSAttentionConfig,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: GPTOSSRMSNormConfig = attrs.field(
        factory=GPTOSSRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: GPTOSSMoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> SparseTransformerBlock:
        return SparseTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


@attrs.define(slots=False)
class GPTOSSTransformerConfig(
    HybridBlockTransformerConfigBase[
        GPTOSSTransformerBlockConfig, GPTOSSTransformerBlockConfig, "Transformer"
    ]
):
    bias: bool = True
    full_attention_block: GPTOSSTransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    linear_attention_block: GPTOSSTransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: GPTOSSRMSNormConfig = attrs.field(
        factory=GPTOSSRMSNormConfig,
        converter=attrs.Converter(fill_transformer_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @property
    def attention_mask_spec(self) -> tuple[AttentionMaskConfigRegistry, bool]:
        attention = (
            self.full_attention_block.attention
            if self.full_attention_layers
            else self.linear_attention_block.attention
        )
        return attention.attention_mask_config, attention.causal

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        require_uniform_norm_eps(
            (
                self.norm,
                self.full_attention_block.pre_attn_norm,
                self.full_attention_block.pre_ffn_norm,
                self.linear_attention_block.pre_attn_norm,
                self.linear_attention_block.pre_ffn_norm,
            ),
            model_name="GPT-OSS",
        )
        full, sliding = self.full_attention_block, self.linear_attention_block
        if (full.num_experts, full.top_k, full.feed_forward.experts.hidden_dim) != (
            sliding.num_experts,
            sliding.top_k,
            sliding.feed_forward.experts.hidden_dim,
        ):
            raise ValueError(
                "GPT-OSS requires the same expert dimensions in every layer"
            )
        full_attention, sliding_attention = full.attention, sliding.attention
        if (
            full_attention.n_heads,
            full_attention.n_kv_heads,
            full_attention.head_dim,
            full_attention.bias,
            full_attention.output_bias,
            full_attention.rope,
        ) != (
            sliding_attention.n_heads,
            sliding_attention.n_kv_heads,
            sliding_attention.head_dim,
            sliding_attention.bias,
            sliding_attention.output_bias,
            sliding_attention.rope,
        ):
            raise ValueError(
                "GPT-OSS requires matching attention dimensions and RoPE in every layer"
            )
        if full_attention.sliding_window is not None:
            raise ValueError(
                "GPT-OSS full-attention blocks must not use a sliding window"
            )
        if (
            len(set(self.full_attention_layers)) < self.num_layers
            and sliding_attention.sliding_window is None
        ):
            raise ValueError(
                "GPT-OSS sliding-attention blocks require a sliding window"
            )

    def build_module(self) -> Transformer:
        return Transformer(self)


@attrs.define(slots=False)
class GPTOSSLanguageModelConfig(
    LanguageModelConfigBase["GPTOSSLanguageModel"], HFConfigConvertible[GptOssConfig]
):
    type: ClassVar = "GPT-OSS"
    max_position_embeddings: int = 131072
    transformer: GPTOSSTransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: GptOssConfig, /) -> Self:
        check_common_hf_import_constraints(
            model_name="GPT-OSS",
            hidden_act=hf_config.hidden_act,
            attention_dropout=hf_config.attention_dropout,
            tie_word_embeddings=hf_config.tie_word_embeddings,
        )
        rope = hf_config.rope_parameters
        if rope is None or rope.get("rope_type") != "yarn":
            raise ValueError("GPT-OSS requires YaRN rotary embeddings")
        if rope.get("partial_rotary_factor", 1.0) != 1.0 or any(
            rope.get(key) is not None for key in ("mscale", "mscale_all_dim")
        ):
            raise ValueError("GPT-OSS does not support partial or mscale YaRN settings")
        attention_factor = rope.get("attention_factor")
        if attention_factor not in (None, 1.0, 1.0 + 0.1 * math.log(rope["factor"])):
            raise ValueError("GPT-OSS cannot represent this YaRN attention_factor")
        layer_types = hf_config.layer_types
        if layer_types is None or len(layer_types) != hf_config.num_hidden_layers:
            raise ValueError("GPT-OSS requires one attention type per layer")
        if set(layer_types) - {"sliding_attention", "full_attention"}:
            raise ValueError(
                "GPT-OSS only supports sliding_attention and full_attention"
            )

        def block(window: int | None) -> GPTOSSTransformerBlockConfig:
            return GPTOSSTransformerBlockConfig(
                num_experts=hf_config.num_local_experts,
                top_k=hf_config.num_experts_per_tok,
                pre_attn_norm=GPTOSSRMSNormConfig(eps=hf_config.rms_norm_eps),
                pre_ffn_norm=GPTOSSRMSNormConfig(eps=hf_config.rms_norm_eps),
                attention=GPTOSSAttentionConfig(
                    n_heads=hf_config.num_attention_heads,
                    n_kv_heads=hf_config.num_key_value_heads,
                    head_dim=hf_config.head_dim,
                    bias=hf_config.attention_bias,
                    output_bias=hf_config.attention_bias,
                    sliding_window=window,
                    rope=YaRNRoPEConfig(
                        theta=rope["rope_theta"],
                        scale_factor=rope["factor"],
                        original_max_pos_emb=rope["original_max_position_embeddings"],
                        fast_rot_thresh=rope.get("beta_fast", 32.0),
                        slow_rot_thresh=rope.get("beta_slow", 1.0),
                        truncate=rope.get("truncate", False),
                        disable_attention_scaling=attention_factor == 1.0,
                    ),
                ),
                feed_forward=GPTOSSMoEConfig(
                    router=TopKRouterConfig(bias=True, router_dtype="float32"),
                    experts=GPTOSSExpertsConfig(hidden_dim=hf_config.intermediate_size),
                ),
            )

        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            max_position_embeddings=hf_config.max_position_embeddings,
            transformer=GPTOSSTransformerConfig(
                num_layers=hf_config.num_hidden_layers,
                full_attention_layers=[
                    index
                    for index, kind in enumerate(layer_types)
                    if kind == "full_attention"
                ],
                full_attention_block=block(None),
                linear_attention_block=block(hf_config.sliding_window),
                norm=GPTOSSRMSNormConfig(eps=hf_config.rms_norm_eps),
                load_balancing_loss=LoadBalancingLossConfig(
                    coef=hf_config.router_aux_loss_coef
                )
                if hf_config.router_aux_loss_coef
                else None,
            ),
        )

    def to_hf_config(self) -> GptOssConfig:
        transformer = self.transformer
        block = transformer.full_attention_block
        attention = block.attention
        rope = attention.rope
        return GptOssConfig(
            architectures=["GptOssForCausalLM"],
            hidden_size=self.dim,
            intermediate_size=block.feed_forward.experts.hidden_dim,
            vocab_size=self.num_token_embeddings,
            num_hidden_layers=transformer.num_layers,
            num_local_experts=block.num_experts,
            num_experts_per_tok=block.top_k,
            num_attention_heads=attention.n_heads,
            num_key_value_heads=attention.n_kv_heads,
            head_dim=attention.head_dim,
            attention_bias=attention.bias,
            attention_dropout=0.0,
            hidden_act="silu",
            tie_word_embeddings=False,
            initializer_range=self.base_init_std,
            rms_norm_eps=transformer.norm.eps,
            max_position_embeddings=self.max_position_embeddings,
            sliding_window=transformer.linear_attention_block.attention.sliding_window,
            layer_types=[
                "full_attention"
                if index in transformer.full_attention_layers
                else "sliding_attention"
                for index in range(transformer.num_layers)
            ],
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": rope.theta,
                "factor": rope.scale_factor,
                "original_max_position_embeddings": rope.original_max_pos_emb,
                "beta_fast": rope.fast_rot_thresh,
                "beta_slow": rope.slow_rot_thresh,
                "truncate": rope.truncate,
                **({"attention_factor": 1.0} if rope.disable_attention_scaling else {}),
            },
            router_aux_loss_coef=transformer.load_balancing_loss.coef
            if transformer.load_balancing_loss is not None
            else 0.0,
        )

    def build_module(self) -> "GPTOSSLanguageModel":
        return GPTOSSLanguageModel(self)


class GPTOSSLanguageModel(LanguageModel):
    config: GPTOSSLanguageModelConfig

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


def _preset_transformer(
    *,
    layers: int,
    experts: int,
    hidden_dim: int = 2880,
    heads: int = 64,
    kv_heads: int = 8,
) -> GPTOSSTransformerConfig:
    def block(window: int | None) -> GPTOSSTransformerBlockConfig:
        return GPTOSSTransformerBlockConfig(
            num_experts=experts,
            top_k=4,
            attention=GPTOSSAttentionConfig(
                n_heads=heads, n_kv_heads=kv_heads, sliding_window=window
            ),
            feed_forward=GPTOSSMoEConfig(
                experts=GPTOSSExpertsConfig(hidden_dim=hidden_dim)
            ),
        )

    return GPTOSSTransformerConfig(
        num_layers=layers,
        full_attention_layers=list(range(1, layers, 2)),
        full_attention_block=block(None),
        linear_attention_block=block(128),
        load_balancing_loss=LoadBalancingLossConfig(coef=0.9),
    )


@attrs.define(slots=False)
class GPTOSS20BLanguageModelConfig(GPTOSSLanguageModelConfig):
    type: ClassVar = "GPT-OSS-20B"
    dim: int = 2880
    num_token_embeddings: int = 201088
    transformer: GPTOSSTransformerConfig = attrs.field(
        factory=lambda: _preset_transformer(layers=24, experts=32),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class GPTOSS120BLanguageModelConfig(GPTOSSLanguageModelConfig):
    type: ClassVar = "GPT-OSS-120B"
    dim: int = 2880
    num_token_embeddings: int = 201088
    transformer: GPTOSSTransformerConfig = attrs.field(
        factory=lambda: _preset_transformer(layers=36, experts=128),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class GPTOSSDebugLanguageModelConfig(GPTOSSLanguageModelConfig):
    type: ClassVar = "GPT-OSS-debug"
    dim: int = 128
    num_token_embeddings: int = 512
    transformer: GPTOSSTransformerConfig = attrs.field(
        factory=lambda: _preset_transformer(
            layers=4, experts=8, hidden_dim=192, heads=8, kv_heads=2
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

# flake8: noqa: F722
import functools
import math
from collections.abc import Sequence
from typing import Any, ClassVar, Generic, Self, TypeVar, cast

import attrs
import torch
import tyro
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.conversion import (
    Combine,
    Conversion,
    Fuse,
    HFConversionContext,
    HFConversionMixin,
)
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.context_parallel import CPConfig
from ydt_core.distributed.context_parallel.ulysses import UlyssesSDPA
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.experimental.optim.optimizers2d.per_head import PerHeadOptimizer2dModule
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import initialize_linear_normal
from ydt_core.nn.modules import (
    replace_if_missing,
)
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.norm import NormBase, NormConfigBase, NormConfigRegistry
from ydt_core.nn.modules.rope import (
    RoPE,
    RoPEConfigBase,
    RoPEConfigRegistry,
    VisionRotaryConfig,
)

from ._base import (
    AttentionBase,
    AttentionCompileConfig,
    AttentionConfigBase,
    AttentionStateCache,
)
from .mask import (
    AttentionMask,
    AttentionMaskConfigRegistry,
    DocumentAttentionMaskConfig,
)
from .mla import MLACache, MultiHeadLatentAttentionConfig
from .sdpa import SDPABase, SDPAWithKVCacheBase, TorchSDPA


def fill_rope_defaults[RoPEConfigT: RoPEConfigBase[RoPE]](
    rope: RoPEConfigT,
    self: "GroupedQueryAttentionConfigBase[GroupedQueryAttention]",
) -> RoPEConfigT:
    return replace_if_missing(rope, dim=self.head_dim)


def fill_mla_defaults(
    mla: MultiHeadLatentAttentionConfig,
    self: "GroupedQueryAttentionConfigBase[GroupedQueryAttention]",
) -> MultiHeadLatentAttentionConfig:
    return replace_if_missing(
        mla,
        dim=self.dim,
        bias=self.bias,
        n_heads=self.n_heads,
        n_kv_heads=self.n_kv_heads,
    )


def fill_qk_norm_defaults[NormConfigT: NormConfigBase[NormBase]](
    qk_norm: NormConfigT,
    self: "GroupedQueryAttentionConfigBase[GroupedQueryAttention]",
) -> NormConfigT:
    return replace_if_missing(qk_norm, dim=self.head_dim, bias=self.bias)


def fill_n_kv_heads(
    n_kv_heads: int,
    self: "GroupedQueryAttentionConfigBase[GroupedQueryAttention]",
) -> int:
    if n_kv_heads is tyro.MISSING:
        n_kv_heads = self.n_heads
    return n_kv_heads


def fill_kv_dim(
    kv_dim: int,
    self: "GroupedQueryAttentionConfigBase[GroupedQueryAttention]",
) -> int:
    if kv_dim is tyro.MISSING:
        kv_dim = self.dim
    return kv_dim


def fill_out_dim(
    out_dim: int,
    self: "GroupedQueryAttentionConfigBase[GroupedQueryAttention]",
) -> int:
    if out_dim is tyro.MISSING:
        out_dim = self.dim
    return out_dim


AttentionModuleT_co = TypeVar(
    "AttentionModuleT_co", bound="GroupedQueryAttention", covariant=True
)


class SigmoidGate(CompiledModuleBase[CompileConfig]):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        return x * torch.sigmoid(gate)


@attrs.define(slots=False)
class GroupedQueryAttentionConfigBase(
    AttentionConfigBase[AttentionModuleT_co],
    Generic[AttentionModuleT_co],  # noqa: UP046
):
    n_heads: int = attrs.field(kw_only=True)
    n_kv_heads: int = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_n_kv_heads, takes_self=True),  # type: ignore[misc, call-overload]
    )
    head_dim: int = attrs.field(kw_only=True)
    kv_dim: int = attrs.field(
        default=tyro.MISSING,
        converter=attrs.Converter(fill_kv_dim, takes_self=True),  # type: ignore[misc, call-overload]
    )
    out_dim: int = attrs.field(
        default=tyro.MISSING,
        converter=attrs.Converter(fill_out_dim, takes_self=True),  # type: ignore[misc, call-overload]
    )
    rope: RoPEConfigBase[RoPE] | None = None
    causal: bool = True
    softmax_scale: float | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            attrs.validators.and_(attrs.validators.gt(0), attrs.validators.lt(math.inf))
        ),
    )
    attention_dropout: float = attrs.field(
        default=0.0,
        kw_only=True,
        validator=attrs.validators.and_(attrs.validators.ge(0), attrs.validators.lt(1)),
    )
    sliding_window: int | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            attrs.validators.and_(
                attrs.validators.instance_of(int), attrs.validators.gt(0)
            )
        ),
    )
    learnable_sinks: bool = False
    preserve_dtype_params: ClassVar[tuple[str, ...]] = ("sinks",)
    # Packed-attention semantics used by mask-capable backends.
    attention_mask_config: AttentionMaskConfigRegistry = attrs.field(
        factory=DocumentAttentionMaskConfig,
        validator=attrs.validators.instance_of(DocumentAttentionMaskConfig),
    )
    qk_norm: NormConfigBase[NormBase] | None = None
    gated: bool = False
    mla: MultiHeadLatentAttentionConfig | None = None

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Q/K/V or four MLA linears, then attention and one output projection.

        Each linear has two adjoints; gated GQA adds one linear. MLA permits
        different QK/value widths. attention_products adds backward score replay
        for HFU. Model FLOPs count the pairs allowed by each document's mask.
        """
        if precision.dtype not in ("float16", "bfloat16"):
            raise NotImplementedError(
                "The fused-training attention recipe requires FP16/BF16 inputs"
            )
        if self.mla is None and self.dim != self.kv_dim:
            raise NotImplementedError(
                "Batch FLOPs currently support self-attention only"
            )
        if type(self.attention_mask_config) is not DocumentAttentionMaskConfig:
            raise NotImplementedError(
                "Only document attention masks have a pair formula"
            )
        workload = flops.FlopWorkload(sequence_lengths)
        rows = workload.num_tokens
        width = self.n_heads * self.head_dim
        if self.rope is not None:
            rotary_width = self.rope.dim * (
                2 if isinstance(self.rope, VisionRotaryConfig) else 1
            )
            if rotary_width != self.head_dim:
                raise ValueError("Rotary width must match head_dim")
        value_dim = self.head_dim
        if self.mla is not None:
            if self.gated or self.rope is not None or self.qk_norm is not None:
                raise ValueError(
                    "MLA requires ungated attention without outer RoPE/norm"
                )
            if (
                self.mla.dim != self.dim
                or self.mla.qk_head_dim != self.head_dim
                or self.mla.n_heads != self.n_heads
                or self.mla.n_kv_heads != self.n_kv_heads
            ):
                raise ValueError("MLA dimensions must match the attention wrapper")
            total = self.mla.flops_per_batch(sequence_lengths, precision=precision)
            value_dim = self.mla.v_head_dim
        else:
            total = flops.linear(
                rows, self.dim, width, precision=precision
            ) + 2 * flops.linear(
                rows,
                self.kv_dim,
                self.n_kv_heads * self.head_dim,
                precision=precision,
            )
        total += flops.attention_products(
            workload,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            causal=self.causal,
            sliding_window=self.sliding_window,
            value_dim=value_dim,
            precision=precision,
        ) + flops.linear(
            rows,
            self.n_heads * value_dim,
            self.out_dim,
            precision=precision,
        )
        if self.gated:
            total += flops.linear(rows, self.dim, width, precision=precision)
        return total


@attrs.define(slots=False)
class GroupedQueryAttentionConfig(
    GroupedQueryAttentionConfigBase["GroupedQueryAttention"]
):
    type: ClassVar = "GroupedQueryAttention"

    rope: RoPEConfigRegistry | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_rope_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    qk_norm: NormConfigRegistry | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_qk_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    mla: MultiHeadLatentAttentionConfig | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_mla_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )

    def build_module(self) -> "GroupedQueryAttention":
        return GroupedQueryAttention(self)


@pp_module_factory(physical_resource="GPU")
class GroupedQueryAttention(HFConversionMixin, PerHeadOptimizer2dModule, AttentionBase):
    config: GroupedQueryAttentionConfigBase[Self]
    sinks: Float[torch.nn.Parameter, " {self.config.n_heads}"] | None

    def __init__(self, config: GroupedQueryAttentionConfigBase[Self]):
        super().__init__(config=config)
        input_reset = functools.partial(
            initialize_linear_normal,
            std=config.initialization.input_std,
        )

        if config.mla is None:
            self.per_head_projections = {
                "q_proj.weight": (0, config.n_heads),
                "k_proj.weight": (0, config.n_kv_heads),
                "v_proj.weight": (0, config.n_kv_heads),
                "o_proj.weight": (1, config.n_heads),
            }
            self.q_proj = LinearWithResetParameters(
                config.dim,
                config.n_heads * config.head_dim,
                bias=config.bias,
                reset_parameters_fn=input_reset,
            )
            self.k_proj = LinearWithResetParameters(
                config.kv_dim,
                config.n_kv_heads * config.head_dim,
                bias=config.bias,
                reset_parameters_fn=input_reset,
            )
            self.v_proj = LinearWithResetParameters(
                config.kv_dim,
                config.n_kv_heads * config.head_dim,
                bias=config.bias,
                reset_parameters_fn=input_reset,
            )
        else:
            self.per_head_projections = {
                "mla.q_b_proj.weight": (0, config.n_heads),
                "mla.kv_b_proj.weight": (0, config.n_kv_heads),
                "o_proj.weight": (1, config.n_heads),
            }
            mla_config = config.mla

            if config.rope is not None or config.qk_norm is not None:
                raise ValueError("MLA requires None for rope and qk_norm")

            if config.gated:
                raise ValueError("Gated MLA is not supported")

            if mla_config.qk_head_dim != config.head_dim:
                raise ValueError("MLA requires mla.qk_head_dim == head_dim")

            if mla_config.n_heads != config.n_heads:
                raise ValueError("MLA requires mla.n_heads == n_heads")

            if mla_config.n_kv_heads != config.n_kv_heads:
                raise ValueError("MLA requires mla.n_kv_heads == n_kv_heads")

            self.mla = attrs.evolve(
                mla_config,
                input_std=config.initialization.input_std,
            ).build_module()

        self.value_head_dim = (
            config.head_dim if config.mla is None else config.mla.v_head_dim
        )

        self.o_proj = LinearWithResetParameters(
            config.n_heads * self.value_head_dim,
            config.out_dim,
            bias=config.output_bias,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal,
                std=config.initialization.output_std,
            ),
        )

        if config.gated:
            self.per_head_projections["g_proj.weight"] = (0, config.n_heads)
            self.g_proj = LinearWithResetParameters(
                config.dim,
                config.n_heads * config.head_dim,
                bias=config.bias,
                reset_parameters_fn=input_reset,
            )
            self.sigmoid_gate = SigmoidGate()
        if config.rope is not None:
            self.rope = config.rope.build_module()
        if config.qk_norm is not None:
            self.q_norm = config.qk_norm.build_module()
            self.k_norm = config.qk_norm.build_module()
        self.register_parameter(
            "sinks",
            torch.nn.Parameter(torch.empty(config.n_heads))
            if config.learnable_sinks
            else None,
        )
        self.reset_parameters()
        # Optimizations may replace this backend before the first forward.
        # SDPA with jagged tensors doesn't support attn masks yet.
        self.sdpa_impl: SDPABase = TorchSDPA(config, defer_validation=True)

    def reset_parameters(self) -> None:
        if self.sinks is not None:
            torch.nn.init.normal_(self.sinks, std=self.config.initialization.input_std)

    def apply_cp(
        self,
        config: CPConfig,
        cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        super().apply_cp(config, cp_mesh, comm_group)
        self.sdpa_impl = UlyssesSDPA(self.sdpa_impl, cp_mesh)

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        if self.config.mla is not None:
            self.mla.rope.warm_up_buffers(max_position_idx=max_position_idx)
        elif self.config.rope is not None:
            self.rope.warm_up_buffers(max_position_idx=max_position_idx)

    def apply_compile(self, config: AttentionCompileConfig) -> Self:
        if config.rope is not None:
            if self.config.mla is not None:
                self.mla.rope.apply_compile(config.rope)
            else:
                assert self.config.rope is not None
                self.rope.apply_compile(config.rope)
        if config.qk_norm is not None:
            assert self.config.qk_norm is not None
            self.q_norm.apply_compile(config.qk_norm)
            self.k_norm.apply_compile(config.qk_norm)
        if config.sigmoid_gate is not None:
            assert self.config.gated, "sigmoid_gate compile requires gated=True"
            self.sigmoid_gate.apply_compile(config.sigmoid_gate)
        super().apply_compile(config)
        return self

    @jaxtyped(typechecker=beartype)
    def forward(  # noqa: PLR0912, PLR0915
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        /,
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        kv_x: Float[Tensor, "kv_t {self.config.kv_dim}"] | None = None,
        kv_position_indices: Int[Tensor, " kv_t"]
        | Int[Tensor, "kv_t 2"]
        | Int[Tensor, "kv_t 3"]
        | None = None,
        kv_sequence_data: SequenceData | None = None,
        state_cache: AttentionStateCache | None = None,
    ) -> Float[Tensor, "t {self.config.out_dim}"]:
        self.save_activation_stat("input", x, ReduceOp.ABSMAX)

        resolved_kv_sequence_data = (
            kv_sequence_data if kv_sequence_data is not None else sequence_data
        )

        if self.config.mla is None:
            sdpa_state_cache = state_cache
            xq, xk, xv, xg = self._qkvg_proj(x, kv_x=kv_x if kv_x is not None else x)
        else:
            if kv_x is not None:
                raise ValueError("MLA does not support separate kv_x")

            mla_cache = (
                self._prepare_mla_cache(state_cache, sequence_data, kv_sequence_data)
                if state_cache is not None
                else None
            )

            if (
                mla_cache is not None
                and sequence_data.max_length == 1
                and self.config.sliding_window is None
                and self.sinks is None
            ):
                if attention_mask is not None:
                    raise ValueError(
                        "Optimized MLA decode does not support custom attention_mask yet"
                    )

                q_pass, q_rot, kv_latent, k_rot = self.mla.project_latent(
                    x,
                    position_indices=position_indices,
                    max_position_idx=max_position_idx,
                    sequence_data=sequence_data,
                    state_cache=mla_cache,
                )
                assert mla_cache.sequence_data is not None

                x = self.mla.optimized_decode(
                    q_pass,
                    q_rot,
                    kv_latent,
                    k_rot,
                    query_sequence_data=sequence_data,
                    kv_sequence_data=mla_cache.sequence_data,
                    causal=self.config.causal,
                    softmax_scale=self.config.softmax_scale,
                )
                self.save_activation_stat("sdpa_out", x, ReduceOp.ABSMAX)

                x = self._output_proj(x)
                self.save_activation_stat("output", x, ReduceOp.ABSMAX)
                return x

            sdpa_state_cache = None
            xq, xk, xv = self.mla(
                x,
                position_indices=position_indices,
                max_position_idx=max_position_idx,
                sequence_data=sequence_data,
                state_cache=mla_cache,
            )

            if mla_cache is not None:
                assert mla_cache.sequence_data is not None
                resolved_kv_sequence_data = mla_cache.sequence_data

            xg = None

        self.save_activation_stat("xq", xq, ReduceOp.ABSMAX)
        self.save_activation_stat("xk", xk, ReduceOp.ABSMAX)
        self.save_activation_stat("xv", xv, ReduceOp.ABSMAX)

        if xg is not None:
            self.save_activation_stat("xg", xg, ReduceOp.ABSMAX)

        if self.config.qk_norm:
            xq = self.q_norm(xq)
            xk = self.k_norm(xk)
            self.save_activation_stat("xq_norm", xq, ReduceOp.ABSMAX)
            self.save_activation_stat("xk_norm", xk, ReduceOp.ABSMAX)

        if self.config.rope is not None:
            xq, xk = self.rope(
                xq,
                xk,
                position_indices=position_indices,
                kv_position_indices=kv_position_indices,
                max_position_idx=max_position_idx,
            )
            self.save_activation_stat("xq_rope", xq, ReduceOp.ABSMAX)
            self.save_activation_stat("xk_rope", xk, ReduceOp.ABSMAX)

        if sdpa_state_cache is not None:
            assert isinstance(self.sdpa_impl, SDPAWithKVCacheBase)

        if attention_mask is None and self.sdpa_impl.requires_attention_mask:
            cp_size = self.cp_mesh.size() if self.cp_mesh is not None else 1
            mask_kv_sequence_data = resolved_kv_sequence_data

            if (
                sdpa_state_cache is not None
                and sdpa_state_cache.sequence_data is not None
            ):
                mask_kv_sequence_data = SequenceData.from_lengths(
                    sdpa_state_cache.sequence_data.lengths_cpu
                    + resolved_kv_sequence_data.lengths_cpu
                ).to(sdpa_state_cache.sequence_data.lengths.device)

            attention_mask = self.sdpa_impl.attention_mask_config.build_attention_mask(
                sequence_offsets=sequence_data.offsets,
                kv_sequence_offsets=mask_kv_sequence_data.offsets,
                q_length=xq.size(0) * cp_size,
                kv_length=(
                    cast("int", mask_kv_sequence_data.offsets_cpu[-1].item())
                    if sdpa_state_cache is not None
                    else xk.size(0) * cp_size
                ),
                causal=self.config.causal,
            )

        sdpa_kwargs: dict[str, Any] = {}
        if self.sinks is not None:
            sdpa_kwargs["sinks"] = self.sinks
        if sdpa_state_cache is not None:
            sdpa_kwargs["state_cache"] = sdpa_state_cache

        x = self.sdpa_impl(
            xq,
            xk,
            xv,
            sequence_data=sequence_data,
            kv_sequence_data=resolved_kv_sequence_data,
            attention_mask=attention_mask,
            dropout_p=self.config.attention_dropout if self.training else 0.0,
            **sdpa_kwargs,
        )
        del xq, xk, xv
        self.save_activation_stat("sdpa_out", x, ReduceOp.ABSMAX)
        if self.config.gated:
            assert xg is not None, "xg is None but gated is True"
            x = self.sigmoid_gate(x, xg)
            del xg
            self.save_activation_stat("gated_sdpa_out", x, ReduceOp.ABSMAX)
        x = self._output_proj(x)
        self.save_activation_stat("output", x, ReduceOp.ABSMAX)
        return x

    def _prepare_mla_cache(
        self,
        state_cache: AttentionStateCache,
        sequence_data: SequenceData,
        kv_sequence_data: SequenceData | None,
    ) -> MLACache:
        if self.cp_mesh is not None:
            raise NotImplementedError(
                "Compact MLA cache does not support context parallelism yet"
            )

        if kv_sequence_data is not None and kv_sequence_data is not sequence_data:
            raise ValueError(
                "MLA requires kv_sequence_data to be the same as sequence_data"
            )

        if (
            state_cache.k is not None
            or state_cache.v is not None
            or state_cache.sequence_data is not None
        ):
            raise ValueError("MLA requires empty expanded-cache fields")

        if state_cache.mla is None:
            state_cache.mla = MLACache()

        return state_cache.mla

    @jaxtyped(typechecker=beartype)
    def _qkvg_proj(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        kv_x: Float[Tensor, "kv {self.config.kv_dim}"],
    ) -> tuple[
        Float[Tensor, "t {self.config.n_heads} {self.config.head_dim}"],
        Float[Tensor, "kv {self.config.n_kv_heads} {self.config.head_dim}"],
        Float[Tensor, "kv {self.config.n_kv_heads} {self.config.head_dim}"],
        Float[Tensor, "t {self.config.n_heads} {self.config.head_dim}"] | None,
    ]:
        xq, xk, xv, xg = (
            self.q_proj(x),
            self.k_proj(kv_x),
            self.v_proj(kv_x),
            self.g_proj(x) if self.config.gated else None,
        )
        return (
            xq.view((xq.size(0), self.config.n_heads, self.config.head_dim)),
            xk.view((xk.size(0), self.config.n_kv_heads, self.config.head_dim)),
            xv.view((xv.size(0), self.config.n_kv_heads, self.config.head_dim)),
            (
                xg.view((xg.size(0), self.config.n_heads, self.config.head_dim))
                if xg is not None
                else None
            ),
        )

    @jaxtyped(typechecker=beartype)
    def _output_proj(
        self, x: Float[Tensor, "t {self.config.n_heads} {self.value_head_dim}"]
    ) -> Float[Tensor, "t {self.config.out_dim}"]:
        return self.o_proj(x.view((x.size(0), -1)))

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        if self.config.mla is not None:
            return Combine(
                ctx.module(self.mla, "mla", ""),
                ctx.module(self.o_proj, "o_proj", weight_dim=1),
            )
        children = [
            query_projections(self, ctx, self.config.gated, self.config.n_heads)
        ]
        if self.config.learnable_sinks:
            children.append(ctx.tensor("sinks"))
        if self.config.qk_norm is not None:
            children.extend(
                (ctx.module(self.q_norm, "q_norm"), ctx.module(self.k_norm, "k_norm"))
            )
        if isinstance(self.sdpa_impl, torch.nn.Module):
            children.append(ctx.module(self.sdpa_impl, "sdpa_impl", ""))
        return Combine(*children)

    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        if "sinks" in state_dict:
            raise ValueError(
                "Attention sinks must use a vector optimizer, not a 2D optimizer."
            )
        return super().transform_2d(state_dict)


def query_projections(
    module: torch.nn.Module,
    ctx: HFConversionContext,
    gated: bool,
    num_heads: int,
    *,
    qkv_name: str | None = None,
    qkv_sizes: tuple[int, int, int] | None = None,
    output_name: str = "o_proj",
) -> Conversion:
    query_name = "q_proj" if qkv_name is None else qkv_name
    q = ctx.module(module.q_proj, "q_proj", query_name)
    if gated:
        q = Fuse(q, ctx.module(module.g_proj, "g_proj", query_name), heads=num_heads)
    k = ctx.module(module.k_proj, "k_proj", qkv_name)
    v = ctx.module(module.v_proj, "v_proj", qkv_name)
    out = ctx.module(module.o_proj, "o_proj", output_name)
    if qkv_name is not None:
        return Combine(Fuse(q, k, v, sizes=qkv_sizes), out)
    return Combine(q, k, v, out)

# flake8: noqa: F722
import functools
import math
from collections.abc import Callable, Sequence
from typing import ClassVar, Generic, Self, TypeVar, cast

import attrs
import torch
import torch.nn as nn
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
from ydt_core.data.attention_mask import AttentionMask
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.context_parallel import CPConfig
from ydt_core.distributed.context_parallel.ulysses import UlyssesGatedDeltaRule
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    GATED_DELTA_NET_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.experimental.optim.optimizers2d.per_head import PerHeadOptimizer2dModule
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import initialize_linear_normal
from ydt_core.nn.modules import replace_if_missing
from ydt_core.nn.modules.attention.delta_rule import (
    FLAGatedDeltaRule,
    GatedDeltaRuleBase,
)
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.norm import (
    NormBase,
    NormConfigBase,
    NormConfigRegistry,
    RMSNormConfig,
)

from ._base import (
    AttentionBase,
    AttentionCompileConfig,
    AttentionConfigBase,
    AttentionStateCache,
)


def fill_o_norm_defaults[NormConfigT: NormConfigBase[NormBase]](
    o_norm: NormConfigT,
    self: "GatedDeltaNetConfigBase[GatedDeltaNet]",
) -> NormConfigT:
    return replace_if_missing(o_norm, dim=self.head_v_dim, bias=self.bias)


class NormGate(CompiledModuleBase[CompileConfig]):
    def __init__(
        self,
        activation: Callable[[Tensor], Tensor] = torch.nn.functional.silu,
        *,
        compute_in_fp32: bool = False,
    ) -> None:
        super().__init__()
        self.activation = activation
        self.compute_in_fp32 = compute_in_fp32

    def forward(
        self, x: torch.Tensor, norm_module: torch.nn.Module, gate: torch.Tensor
    ) -> torch.Tensor:
        if self.compute_in_fp32:
            return cast(
                "torch.Tensor",
                (norm_module(x.float()) * self.activation(gate.float())).to(x.dtype),
            )
        return cast("torch.Tensor", norm_module(x) * self.activation(gate))


GatedDeltaNetModuleT_co = TypeVar(
    "GatedDeltaNetModuleT_co", bound="GatedDeltaNet", covariant=True
)


@attrs.define(slots=False)
class GatedDeltaNetConfigBase(
    AttentionConfigBase[GatedDeltaNetModuleT_co],
    Generic[GatedDeltaNetModuleT_co],  # noqa: UP046
):
    num_v_heads: int = tyro.MISSING
    num_k_heads: int = tyro.MISSING
    head_k_dim: int = tyro.MISSING
    head_v_dim: int = tyro.MISSING
    conv_kernel_size: int = tyro.MISSING
    beta_in_fp32: bool = True
    preserve_dtype_params: ClassVar[tuple[str, ...]] = ("a_log_bias", "dt_bias")
    o_norm: NormConfigBase[NormBase] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_o_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Seven linears (q/k, v/g, a/b, output), each with two adjoint GEMMs.

        Add chunk_delta_rule state/chunk products and backward reconstruction.
        Depthwise QKV convolutions run on scalar cores and are excluded.
        """
        workload = flops.FlopWorkload(sequence_lengths)
        rows = workload.num_tokens
        if (
            min(self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim)
            <= 0
        ):
            raise ValueError(
                "Delta attention head counts and dimensions must be positive"
            )
        if self.bias or self.num_v_heads % self.num_k_heads:
            raise ValueError("Delta attention requires bias=False and divisible heads")
        key_width = self.num_k_heads * self.head_k_dim
        value_width = self.num_v_heads * self.head_v_dim
        projections = 2 * flops.linear(
            rows, self.dim, self.num_v_heads, precision=precision
        ) + flops.linear(rows, self.dim, value_width, precision=precision)
        return (
            projections
            + 2 * flops.linear(rows, self.dim, key_width, precision=precision)
            + flops.linear(rows, self.dim, value_width, precision=precision)
            + flops.chunk_delta_rule(
                workload,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                kind="gdn",
                precision=precision,
            )
            + flops.linear(rows, value_width, self.dim, precision=precision)
        )


@attrs.define(slots=False)
class GatedDeltaNetConfig(GatedDeltaNetConfigBase["GatedDeltaNet"]):
    type: ClassVar = "GatedDeltaNet"

    o_norm: NormConfigRegistry = attrs.field(
        factory=lambda: RMSNormConfig(eps=1e-5),
        converter=attrs.converters.optional(
            attrs.Converter(fill_o_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )

    def build_module(self) -> "GatedDeltaNet":
        return GatedDeltaNet(self)


@pp_module_factory(physical_resource="GPU", op_name=GATED_DELTA_NET_TAG)
class GatedDeltaNet(HFConversionMixin, PerHeadOptimizer2dModule, AttentionBase):
    config: GatedDeltaNetConfigBase[Self]
    hf_input_projections: ClassVar[dict[str, tuple[str, ...]]] = {
        "in_proj_qkv": ("q_proj", "k_proj", "v_proj"),
        "in_proj_b": ("b_proj",),
        "in_proj_a": ("a_proj",),
        "in_proj_z": ("g_proj",),
    }
    hf_input_heads: int | None = None

    def __init__(self, config: GatedDeltaNetConfigBase[Self]):
        super().__init__(config=config)
        self.per_head_projections = {
            "q_proj.weight": (0, config.num_k_heads),
            "k_proj.weight": (0, config.num_k_heads),
            "v_proj.weight": (0, config.num_v_heads),
            "o_proj.weight": (1, config.num_v_heads),
        }

        assert not config.bias, "GDN does not support bias for now"
        assert config.num_v_heads % config.num_k_heads == 0, (
            "num_v_heads must be divisible by num_k_heads"
        )

        key_dim = config.head_k_dim * config.num_k_heads
        value_dim = config.head_v_dim * config.num_v_heads

        self.key_dim = key_dim
        self.value_dim = value_dim

        self.q_conv1d = nn.Conv1d(
            in_channels=key_dim,
            out_channels=key_dim,
            groups=key_dim,
            kernel_size=config.conv_kernel_size,
            padding=config.conv_kernel_size - 1,
            bias=config.bias,
        )
        self.k_conv1d = nn.Conv1d(
            in_channels=key_dim,
            out_channels=key_dim,
            groups=key_dim,
            kernel_size=config.conv_kernel_size,
            padding=config.conv_kernel_size - 1,
            bias=config.bias,
        )
        self.v_conv1d = nn.Conv1d(
            in_channels=value_dim,
            out_channels=value_dim,
            groups=value_dim,
            kernel_size=config.conv_kernel_size,
            padding=config.conv_kernel_size - 1,
            bias=config.bias,
        )

        input_reset = functools.partial(
            initialize_linear_normal,
            std=config.initialization.input_std,
        )
        self.q_proj = LinearWithResetParameters(
            config.dim, key_dim, bias=config.bias, reset_parameters_fn=input_reset
        )
        self.k_proj = LinearWithResetParameters(
            config.dim, key_dim, bias=config.bias, reset_parameters_fn=input_reset
        )
        self.v_proj = LinearWithResetParameters(
            config.dim, value_dim, bias=config.bias, reset_parameters_fn=input_reset
        )
        self.a_proj = LinearWithResetParameters(
            config.dim,
            config.num_v_heads,
            bias=config.bias,
            reset_parameters_fn=input_reset,
        )
        self.b_proj = LinearWithResetParameters(
            config.dim,
            config.num_v_heads,
            bias=config.bias,
            reset_parameters_fn=input_reset,
        )
        self.g_proj = LinearWithResetParameters(
            config.dim, value_dim, bias=config.bias, reset_parameters_fn=input_reset
        )
        self.o_proj = LinearWithResetParameters(
            value_dim,
            config.dim,
            bias=config.output_bias,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal,
                std=config.initialization.output_std,
            ),
        )
        self.o_norm = config.o_norm.build_module()

        self.a_log_bias = nn.Parameter(
            torch.empty(config.num_v_heads)
        )  # WD must be disabled
        self.dt_bias = nn.Parameter(
            torch.empty(config.num_v_heads)
        )  # WD must be disabled

        self.gated_delta_rule_impl: GatedDeltaRuleBase = FLAGatedDeltaRule(config)
        self.norm_gate = NormGate()

        self.reset_parameters()

    def apply_compile(self, config: AttentionCompileConfig) -> Self:
        if config.norm_gate is not None:
            self.norm_gate.apply_compile(config.norm_gate)
        super().apply_compile(config)
        return self

    def apply_cp(
        self,
        config: CPConfig,
        cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        super().apply_cp(config, cp_mesh, comm_group)
        if config.gdn_cp_impl == "ulysses":
            self.gated_delta_rule_impl = UlyssesGatedDeltaRule(
                self.gated_delta_rule_impl, cp_mesh
            )
        elif config.gdn_cp_impl == "fla":
            if not isinstance(self.gated_delta_rule_impl, FLAGatedDeltaRule):
                raise ValueError(
                    "CPConfig.gdn_cp_impl='fla' requires the inner "
                    "gated_delta_rule_impl to be FLAGatedDeltaRule, got "
                    f"{type(self.gated_delta_rule_impl).__name__}."
                )
            self.gated_delta_rule_impl = FLAGatedDeltaRule(self.config, cp_mesh)
        else:
            raise ValueError(f"Unknown CPConfig.gdn_cp_impl: {config.gdn_cp_impl!r}")

    def reset_parameters(self) -> None:
        with torch.no_grad():
            dt_min = 0.001
            dt_max = 0.1
            dt_init_floor = 1e-4
            dt = torch.exp(
                torch.rand_like(self.dt_bias) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            )
            dt = torch.clamp(dt, min=dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias.copy_(inv_dt)

            torch.nn.init.uniform_(self.a_log_bias, 0, 16).log_()

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        /,
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
        kv_x: Tensor | None = None,
        kv_sequence_data: SequenceData | None = None,
        state_cache: AttentionStateCache | None = None,
        attention_mask: AttentionMask | None = None,
    ) -> Float[Tensor, "t {self.config.dim}"]:
        """Forward pass of the linear attention module.

        Returns:
            Tensor: Output tensor linear after attention.
        """
        if kv_x is not None or kv_sequence_data is not None:
            raise ValueError("GatedDeltaNet does not support cross-attention inputs")
        if state_cache is not None and state_cache.sequence_data is not None:
            raise ValueError("GatedDeltaNet state cache does not use sequence metadata")

        self.save_activation_stat("input", x, ReduceOp.ABSMAX)

        xq, xk, xv, xg, alpha, beta = (
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
            self.g_proj(x),
            self.a_proj(x),
            self.b_proj(x),
        )
        self.save_activation_stat("xq", xq, ReduceOp.ABSMAX)
        self.save_activation_stat("xk", xk, ReduceOp.ABSMAX)
        self.save_activation_stat("xv", xv, ReduceOp.ABSMAX)
        self.save_activation_stat("xg", xg, ReduceOp.ABSMAX)
        self.save_activation_stat("alpha", alpha, ReduceOp.ABSMAX)
        self.save_activation_stat("beta", beta, ReduceOp.ABSMAX)

        x = self.gated_delta_rule_impl(
            xq,
            xk,
            xv,
            sequence_data,
            self.q_conv1d.weight,
            self.k_conv1d.weight,
            self.v_conv1d.weight,
            alpha,
            beta,
            self.a_log_bias,
            self.dt_bias,
            state_cache=state_cache,
            attention_mask=attention_mask,
        )
        self.save_activation_stat("gdn_out", x, ReduceOp.ABSMAX)

        xg = xg.view((*xg.shape[:-1], self.config.num_v_heads, self.config.head_v_dim))
        x = self.norm_gate(x, self.o_norm, xg)
        self.save_activation_stat("gated_gdn_out", x, ReduceOp.ABSMAX)
        x = self._output_proj(x)
        self.save_activation_stat("output", x, ReduceOp.ABSMAX)

        return x

    @jaxtyped(typechecker=beartype)
    def _output_proj(
        self, x: Float[Tensor, "t {self.config.num_v_heads} {self.config.head_v_dim}"]
    ) -> Float[Tensor, "t {self.config.dim}"]:
        xo = x.view((*x.shape[:-2], -1))
        xo = self.o_proj(xo)
        return xo

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        sizes = {
            "q": self.key_dim,
            "k": self.key_dim,
            "v": self.value_dim,
            "g": self.value_dim,
            "a": self.config.num_v_heads,
            "b": self.config.num_v_heads,
        }

        def project(
            target: str, names: tuple[str, ...], heads: int | None = None
        ) -> Conversion:
            children = [ctx.module(getattr(self, name), name, target) for name in names]
            if len(children) == 1:
                return children[0]
            return Fuse(
                *children,
                heads=heads,
                sizes=tuple(sizes[name.split("_")[0]] for name in names),
            )

        return Combine(
            project("conv1d", ("q_conv1d", "k_conv1d", "v_conv1d")),
            *(
                project(target, names, self.hf_input_heads)
                for target, names in self.hf_input_projections.items()
            ),
            ctx.tensor("a_log_bias", "A_log"),
            ctx.tensor("dt_bias"),
            ctx.module(self.o_norm, "o_norm", "norm"),
            ctx.module(self.o_proj, "o_proj", "out_proj"),
        )

    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        conv1d_weight_ndim = 3
        result = super().transform_2d(state_dict)
        for key, value in state_dict.items():
            if "conv1d" in key and value.ndim == conv1d_weight_ndim:
                shape_2d = (value.shape[0], value.shape[2])
                plain = value
                if hasattr(plain, "_local_tensor"):
                    plain = plain._local_tensor
                else:
                    plain = plain.view(*shape_2d)
                result[key] = Optimizer2DParam(plain, shape=shape_2d)
        return result

    def reverse_transform_2d(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        conv1d_ns_ndim = 2
        result = super().reverse_transform_2d(state_dict)
        for key, value in result.items():
            if "conv1d" in key and value.ndim == conv1d_ns_ndim:
                result[key] = value.unsqueeze(1)
        return result

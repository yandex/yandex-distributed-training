# flake8: noqa: F722
import functools
import math
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Generic, Self, TypeVar

import attrs
import torch
import torch.nn as nn
import tyro
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.adapters import get_named_parameters
from ydt_core.data.attention_mask import AttentionMask
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.context_parallel import CPConfig
from ydt_core.distributed.context_parallel.ulysses import UlyssesGatedDeltaRule2
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    GATED_DELTA_NET_2_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.experimental.optim.optimizers2d.per_head import PerHeadOptimizer2dModule
from ydt_core.hf_format import HFFormat
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import initialize_linear_normal
from ydt_core.nn.modules import replace_if_missing
from ydt_core.nn.modules.attention.delta_rule_2 import (
    FLAGatedDeltaRule2,
    GatedDeltaRule2Base,
)
from ydt_core.nn.modules.attention.gdn import NormGate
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
    self: "GatedDeltaNet2ConfigBase[GatedDeltaNet2]",
) -> NormConfigT:
    return replace_if_missing(o_norm, dim=self.head_v_dim, bias=self.bias)


GatedDeltaNet2ModuleT_co = TypeVar(
    "GatedDeltaNet2ModuleT_co", bound="GatedDeltaNet2", covariant=True
)


@attrs.define(slots=False)
class GatedDeltaNet2ConfigBase(
    AttentionConfigBase[GatedDeltaNet2ModuleT_co],
    Generic[GatedDeltaNet2ModuleT_co],  # noqa: UP046
):
    """Config for a GatedDeltaNet linear attention module."""

    num_v_heads: int = tyro.MISSING
    """Number of value heads."""
    num_k_heads: int = tyro.MISSING
    """Number of query and key heads."""
    head_k_dim: int = tyro.MISSING
    """Dimension size of key and query attention head."""
    head_v_dim: int = tyro.MISSING
    """Dimension size of value attention head."""
    conv_kernel_size: int = tyro.MISSING
    """Convolution kernel dimension."""
    preserve_dtype_params: ClassVar[tuple[str, ...]] = ("a_log_bias", "dt_bias")
    allow_neg_eigval: bool = False
    """ Allow negative eigenvalues. Default: `False`. If set to `True`, the erase gate `b` will be multiplied by 2. See reference: [Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues](https://arxiv.org/abs/2411.12537)"""
    enable_light_mode: bool = False
    """Enables light mode in GDN-2. In light mode b_proj and w_proj are in bottleneck style."""
    safe_gate: bool = False
    """Use the safe-gate chunk kernel; requires lower_bound in [-5, 0)."""
    lower_bound: float | None = None
    """Use lower_bound * sigmoid(exp(A_log) * (g + dt_bias)) for the log forget gate.

    Requires safe_gate=True. None preserves the unbounded softplus gate.
    Applies to chunk and recurrent modes.
    """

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
        """Ten linears: q/k/v/out, f_a/f_b, g_a/g_b, b/w; light mode uses twelve.

        Light mode replaces b/w with two-stage bottlenecks. Add chunk_delta_rule
        state/chunk products and backward reconstruction.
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
        projections = (
            2 * flops.linear(rows, self.dim, self.head_v_dim, precision=precision)
            + flops.linear(rows, self.head_v_dim, key_width, precision=precision)
            + flops.linear(rows, self.head_v_dim, value_width, precision=precision)
        )
        for width in (key_width, value_width):
            if self.enable_light_mode:
                projections += flops.linear(
                    rows, self.dim, self.head_v_dim, precision=precision
                ) + flops.linear(rows, self.head_v_dim, width, precision=precision)
            else:
                projections += flops.linear(rows, self.dim, width, precision=precision)
        return (
            projections
            + 2 * flops.linear(rows, self.dim, key_width, precision=precision)
            + flops.linear(rows, self.dim, value_width, precision=precision)
            + flops.chunk_delta_rule(
                workload,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                kind="gdn2",
                safe_gate=self.safe_gate,
                precision=precision,
            )
            + flops.linear(rows, value_width, self.dim, precision=precision)
        )

    def __attrs_post_init__(self) -> None:
        min_fla_safe_gate_lower_bound = -5
        if not self.safe_gate and self.lower_bound is not None:
            raise ValueError("lower_bound requires safe_gate=True")
        if self.safe_gate and (
            self.lower_bound is None
            or not min_fla_safe_gate_lower_bound <= self.lower_bound < 0
        ):
            raise ValueError("safe_gate requires lower_bound in [-5, 0)")


@attrs.define(slots=False)
class GatedDeltaNet2Config(GatedDeltaNet2ConfigBase["GatedDeltaNet2"]):
    type: ClassVar = "GatedDeltaNet2"

    o_norm: NormConfigRegistry = attrs.field(
        factory=lambda: RMSNormConfig(eps=1e-5),
        converter=attrs.Converter(fill_o_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "GatedDeltaNet2":
        return GatedDeltaNet2(self)


@pp_module_factory(physical_resource="GPU", op_name=GATED_DELTA_NET_2_TAG)
class GatedDeltaNet2(PerHeadOptimizer2dModule, AttentionBase):
    """GatedDeltaNet2 linear attention module."""

    config: GatedDeltaNet2ConfigBase[Self]

    def __init__(self, config: GatedDeltaNet2ConfigBase[Self]):
        super().__init__(config=config)
        self.per_head_projections = {
            "q_proj.weight": (0, config.num_k_heads),
            "k_proj.weight": (0, config.num_k_heads),
            "v_proj.weight": (0, config.num_v_heads),
            "o_proj.weight": (1, config.num_v_heads),
        }

        assert not config.bias, "GDN2 does not support bias for now"

        assert config.num_v_heads >= config.num_k_heads, (
            f"num_v_heads={config.num_v_heads} must be >= num_k_heads={config.num_k_heads}"
        )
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

        self.f_a_proj = LinearWithResetParameters(
            config.dim,
            config.head_v_dim,
            bias=config.bias,
            reset_parameters_fn=input_reset,
        )
        self.f_b_proj = LinearWithResetParameters(
            config.head_v_dim,
            key_dim,
            bias=config.bias,
            reset_parameters_fn=input_reset,
        )
        self.g_a_proj = LinearWithResetParameters(
            config.dim,
            config.head_v_dim,
            bias=config.bias,
            reset_parameters_fn=input_reset,
        )
        # Match FLA GDN-2: output gate projection has bias on the second linear.
        self.g_b_proj = LinearWithResetParameters(
            config.head_v_dim, value_dim, bias=True, reset_parameters_fn=input_reset
        )

        if config.enable_light_mode:
            self.b_a_proj = LinearWithResetParameters(
                config.dim,
                config.head_v_dim,
                bias=config.bias,
                reset_parameters_fn=input_reset,
            )
            self.b_b_proj = LinearWithResetParameters(
                config.head_v_dim,
                key_dim,
                bias=config.bias,
                reset_parameters_fn=input_reset,
            )
            self.w_a_proj = LinearWithResetParameters(
                config.dim,
                config.head_v_dim,
                bias=config.bias,
                reset_parameters_fn=input_reset,
            )
            self.w_b_proj = LinearWithResetParameters(
                config.head_v_dim,
                value_dim,
                bias=config.bias,
                reset_parameters_fn=input_reset,
            )
        else:
            self.b_proj = LinearWithResetParameters(
                config.dim, key_dim, bias=config.bias, reset_parameters_fn=input_reset
            )
            self.w_proj = LinearWithResetParameters(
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
            torch.empty(config.num_k_heads, dtype=torch.float32)
        )  # WD must be disabled
        self.dt_bias = nn.Parameter(
            torch.empty(key_dim, dtype=torch.float32)
        )  # WD must be disabled

        self.gated_delta_rule_impl: GatedDeltaRule2Base = FLAGatedDeltaRule2(config)
        self.norm_gate = NormGate(activation=torch.sigmoid)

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
            self.gated_delta_rule_impl = UlyssesGatedDeltaRule2(
                self.gated_delta_rule_impl, cp_mesh
            )
        elif config.gdn_cp_impl == "fla":
            self.gated_delta_rule_impl = FLAGatedDeltaRule2(self.config, cp_mesh)
        else:
            raise ValueError(f"Unknown CPConfig.gdn_cp_impl: {config.gdn_cp_impl!r}")

    def reset_parameters(self) -> None:
        with torch.no_grad():
            torch.nn.init.uniform_(self.a_log_bias, 1, 16).log_()

        dt_min = 0.001
        dt_max = 0.1
        dt_init_floor = 1e-4

        with torch.no_grad():
            dt = torch.exp(
                torch.rand_like(self.dt_bias) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            )
            dt = torch.clamp(dt, min=dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias.copy_(inv_dt)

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
            raise ValueError("GatedDeltaNet2 does not support cross-attention inputs")
        if state_cache is not None and state_cache.sequence_data is not None:
            raise ValueError(
                "GatedDeltaNet2 state cache does not use sequence metadata"
            )

        self.save_activation_stat("input", x, ReduceOp.ABSMAX)

        xq, xk, xv, xg, alpha = (
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
            self.g_b_proj(self.g_a_proj(x)),
            self.f_b_proj(self.f_a_proj(x)),
        )
        if self.config.enable_light_mode:
            xb, xw = (
                self.b_b_proj(self.b_a_proj(x)),
                self.w_b_proj(self.w_a_proj(x)),
            )
        else:
            xb, xw = (
                self.b_proj(x),
                self.w_proj(x),
            )
        self.save_activation_stat("xq", xq, ReduceOp.ABSMAX)
        self.save_activation_stat("xk", xk, ReduceOp.ABSMAX)
        self.save_activation_stat("xv", xv, ReduceOp.ABSMAX)
        self.save_activation_stat("xg", xg, ReduceOp.ABSMAX)
        self.save_activation_stat("alpha", alpha, ReduceOp.ABSMAX)
        self.save_activation_stat("xb", xb, ReduceOp.ABSMAX)
        self.save_activation_stat("xw", xw, ReduceOp.ABSMAX)

        x = self.gated_delta_rule_impl(
            xq,
            xk,
            xv,
            sequence_data,
            self.q_conv1d.weight,
            self.k_conv1d.weight,
            self.v_conv1d.weight,
            xb,
            xw,
            alpha,
            self.a_log_bias,
            self.dt_bias,
            state_cache=state_cache,
            training=self.training,
        )
        self.save_activation_stat("gdn_out", x, ReduceOp.ABSMAX)

        xg = xg.view((*xg.shape[:-1], self.config.num_v_heads, self.config.head_v_dim))
        x = self.norm_gate(x, self.o_norm, xg)
        self.save_activation_stat("gated_gdn_out", x, ReduceOp.ABSMAX)
        x = self._output_proj(x)
        self.save_activation_stat("output", x, ReduceOp.ABSMAX)

        return x

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        split_size = (
            self.config.head_k_dim * self.config.num_k_heads,
            self.config.head_k_dim * self.config.num_k_heads,
            self.config.head_v_dim * self.config.num_v_heads,
        )
        if self.config.enable_light_mode:
            bw_state_dict = {
                **{
                    f"b_a_proj.{fqn.removeprefix('b_proj.0.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("b_proj.0.")
                },
                **{
                    f"b_b_proj.{fqn.removeprefix('b_proj.1.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("b_proj.1.")
                },
                **{
                    f"w_a_proj.{fqn.removeprefix('w_proj.0.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("w_proj.0.")
                },
                **{
                    f"w_b_proj.{fqn.removeprefix('w_proj.1.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("w_proj.1.")
                },
            }
        else:
            bw_state_dict = {
                fqn: tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith(("b_proj.", "w_proj."))
            }
        return {
            **{
                f"q_conv1d.{fqn.removeprefix('conv1d.')}": tensor.split(split_size)[0]  # type: ignore[no-untyped-call]
                for fqn, tensor in state_dict.items()
                if fqn.startswith("conv1d.")
            },
            **{
                f"k_conv1d.{fqn.removeprefix('conv1d.')}": tensor.split(split_size)[1]  # type: ignore[no-untyped-call]
                for fqn, tensor in state_dict.items()
                if fqn.startswith("conv1d.")
            },
            **{
                f"v_conv1d.{fqn.removeprefix('conv1d.')}": tensor.split(split_size)[2]  # type: ignore[no-untyped-call]
                for fqn, tensor in state_dict.items()
                if fqn.startswith("conv1d.")
            },
            **{
                f"q_proj.{fqn.removeprefix('in_proj_qkv.')}": tensor.split(split_size)[  # type: ignore[no-untyped-call]
                    0
                ]
                for fqn, tensor in state_dict.items()
                if fqn.startswith("in_proj_qkv.")
            },
            **{
                f"k_proj.{fqn.removeprefix('in_proj_qkv.')}": tensor.split(split_size)[  # type: ignore[no-untyped-call]
                    1
                ]
                for fqn, tensor in state_dict.items()
                if fqn.startswith("in_proj_qkv.")
            },
            **{
                f"v_proj.{fqn.removeprefix('in_proj_qkv.')}": tensor.split(split_size)[  # type: ignore[no-untyped-call]
                    2
                ]
                for fqn, tensor in state_dict.items()
                if fqn.startswith("in_proj_qkv.")
            },
            **({"a_log_bias": state_dict["A_log"]} if "A_log" in state_dict else {}),
            **({"dt_bias": state_dict["dt_bias"]} if "dt_bias" in state_dict else {}),
            **{
                f"o_norm.{fqn.removeprefix('norm.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("norm.")
            },
            **{
                f"o_proj.{fqn.removeprefix('out_proj.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("out_proj.")
            },
            **{
                f"f_a_proj.{fqn.removeprefix('f_proj.0.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("f_proj.0.")
            },
            **{
                f"f_b_proj.{fqn.removeprefix('f_proj.1.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("f_proj.1.")
            },
            **{
                f"g_a_proj.{fqn.removeprefix('g_proj.0.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("g_proj.0.")
            },
            **{
                f"g_b_proj.{fqn.removeprefix('g_proj.1.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("g_proj.1.")
            },
            **bw_state_dict,
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        if self.config.enable_light_mode:
            bw_state_dict = {
                **{
                    f"b_proj.0.{fqn.removeprefix('b_a_proj.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("b_a_proj.")
                },
                **{
                    f"b_proj.1.{fqn.removeprefix('b_b_proj.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("b_b_proj.")
                },
                **{
                    f"w_proj.0.{fqn.removeprefix('w_a_proj.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("w_a_proj.")
                },
                **{
                    f"w_proj.1.{fqn.removeprefix('w_b_proj.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("w_b_proj.")
                },
            }
        else:
            bw_state_dict = {
                fqn: tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith(("b_proj.", "w_proj."))
            }
        return {
            **{
                f"conv1d.{fqn.removeprefix('q_conv1d.')}": torch.cat(
                    (
                        state_dict[f"q_conv1d.{fqn.removeprefix('q_conv1d.')}"],
                        state_dict[f"k_conv1d.{fqn.removeprefix('q_conv1d.')}"],
                        state_dict[f"v_conv1d.{fqn.removeprefix('q_conv1d.')}"],
                    ),
                )
                for fqn in state_dict
                if fqn.startswith("q_conv1d.")
            },
            **{
                f"in_proj_qkv.{fqn.removeprefix('q_proj.')}": torch.cat(
                    (
                        state_dict[f"q_proj.{fqn.removeprefix('q_proj.')}"],
                        state_dict[f"k_proj.{fqn.removeprefix('q_proj.')}"],
                        state_dict[f"v_proj.{fqn.removeprefix('q_proj.')}"],
                    ),
                )
                for fqn in state_dict
                if fqn.startswith("q_proj.")
            },
            **(
                {"A_log": state_dict["a_log_bias"]}
                if "a_log_bias" in state_dict
                else {}
            ),
            **({"dt_bias": state_dict["dt_bias"]} if "dt_bias" in state_dict else {}),
            **{
                f"norm.{fqn.removeprefix('o_norm.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("o_norm.")
            },
            **{
                f"out_proj.{fqn.removeprefix('o_proj.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("o_proj.")
            },
            **{
                f"f_proj.0.{fqn.removeprefix('f_a_proj.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("f_a_proj.")
            },
            **{
                f"f_proj.1.{fqn.removeprefix('f_b_proj.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("f_b_proj.")
            },
            **{
                f"g_proj.0.{fqn.removeprefix('g_a_proj.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("g_a_proj.")
            },
            **{
                f"g_proj.1.{fqn.removeprefix('g_b_proj.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("g_b_proj.")
            },
            **bw_state_dict,
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        if self.config.enable_light_mode:
            bw_fqns = (
                *(f"b_proj.0.{fqn}" for fqn, _ in get_named_parameters(self.b_a_proj)),
                *(f"b_proj.1.{fqn}" for fqn, _ in get_named_parameters(self.b_b_proj)),
                *(f"w_proj.0.{fqn}" for fqn, _ in get_named_parameters(self.w_a_proj)),
                *(f"w_proj.1.{fqn}" for fqn, _ in get_named_parameters(self.w_b_proj)),
            )
        else:
            bw_fqns = (
                *(f"b_proj.{fqn}" for fqn, _ in get_named_parameters(self.b_proj)),
                *(f"w_proj.{fqn}" for fqn, _ in get_named_parameters(self.w_proj)),
            )
        return (
            *(f"conv1d.{fqn}" for fqn, _ in get_named_parameters(self.q_conv1d)),
            *(f"in_proj_qkv.{fqn}" for fqn, _ in get_named_parameters(self.q_proj)),
            "A_log",
            "dt_bias",
            *(f"norm.{fqn}" for fqn, _ in get_named_parameters(self.o_norm)),
            *(f"out_proj.{fqn}" for fqn, _ in get_named_parameters(self.o_proj)),
            *(f"f_proj.0.{fqn}" for fqn, _ in get_named_parameters(self.f_a_proj)),
            *(f"f_proj.1.{fqn}" for fqn, _ in get_named_parameters(self.f_b_proj)),
            *(f"g_proj.0.{fqn}" for fqn, _ in get_named_parameters(self.g_a_proj)),
            *(f"g_proj.1.{fqn}" for fqn, _ in get_named_parameters(self.g_b_proj)),
            *bw_fqns,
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

    @jaxtyped(typechecker=beartype)
    def _output_proj(
        self, x: Float[Tensor, "t {self.config.num_v_heads} {self.config.head_v_dim}"]
    ) -> Float[Tensor, "t {self.config.dim}"]:
        xo = x.view((*x.shape[:-2], -1))
        xo = self.o_proj(xo)
        return xo

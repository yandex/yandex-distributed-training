# flake8: noqa: F722
import functools
import math
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Generic, Self, TypeVar, cast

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
from ydt_core.distributed.context_parallel.ulysses import UlyssesKimiGatedDeltaRule
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.experimental.optim.optimizers2d.per_head import PerHeadOptimizer2dModule
from ydt_core.hf_format import HFFormat
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import initialize_linear_normal
from ydt_core.nn.modules import replace_if_missing
from ydt_core.nn.modules.attention.kimi_delta_rule import (
    FLAKimiGatedDeltaRule,
    KimiGatedDeltaRuleBase,
)
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.norm import (
    NormBase,
    NormConfigBase,
    NormConfigRegistry,
    RMSNormConfig,
)

from ._base import AttentionBase, AttentionConfigBase, AttentionStateCache


def fill_o_norm_defaults[NormConfigT: NormConfigBase[NormBase]](
    o_norm: NormConfigT,
    self: "KimiGatedDeltaNetConfigBase[KimiGatedDeltaNet]",
) -> NormConfigT:
    return replace_if_missing(o_norm, dim=self.head_v_dim, bias=self.bias)


KimiGatedDeltaNetModuleT_co = TypeVar(
    "KimiGatedDeltaNetModuleT_co", bound="KimiGatedDeltaNet", covariant=True
)


@torch.compile()
def fused_norm_gate(
    x: torch.Tensor, norm_module: torch.nn.Module, gate: torch.Tensor
) -> torch.Tensor:
    return cast("torch.Tensor", norm_module(x) * torch.nn.functional.sigmoid(gate))


@attrs.define
class KimiGatedDeltaNetConfigBase(
    AttentionConfigBase[KimiGatedDeltaNetModuleT_co],
    Generic[KimiGatedDeltaNetModuleT_co],  # noqa: UP046
):
    num_v_heads: int = tyro.MISSING
    num_k_heads: int = tyro.MISSING
    head_k_dim: int = tyro.MISSING
    head_v_dim: int = tyro.MISSING
    conv_kernel_size: int = tyro.MISSING
    allow_neg_eigval: bool = False
    """ Allow negative eigenvalues. Default: `False`. If set to `True`, the beta will be multiplied by 2. See reference: [Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues](https://arxiv.org/abs/2411.12537)"""
    zero_init_a_log_bias: bool = False
    """Initialize the per-head log-scale to zero instead of log U[1, 16]."""
    preserve_dtype_params: ClassVar[tuple[str, ...]] = (
        "a_log_bias",
        "dt_bias",
        "q_conv1d.weight",
        "k_conv1d.weight",
        "v_conv1d.weight",
    )
    o_norm: NormConfigBase[NormBase] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_o_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    safe_gate: bool = False
    """Use the safe-gate chunk kernel; requires lower_bound in [-5, 0)."""
    lower_bound: float | None = None
    """
    Lower bound for the forget gate (in log space). Requires safe_gate=True. When set,
    the gate uses ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``,
    replacing ``-exp(A_log) * softplus(g + dt_bias)`` and clamping the output to ``[lower_bound, 0)``.
    """

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Nine linears: q/k/v/out, f_a/f_b, g_a/g_b and b, with two adjoints each.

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
        if self.num_k_heads != self.num_v_heads:
            raise NotImplementedError(
                "The native KDA wrapper does not expand gates to grouped value heads"
            )
        key_width = self.num_k_heads * self.head_k_dim
        value_width = self.num_v_heads * self.head_v_dim
        projections = (
            2 * flops.linear(rows, self.dim, self.head_v_dim, precision=precision)
            + flops.linear(rows, self.head_v_dim, key_width, precision=precision)
            + flops.linear(rows, self.head_v_dim, value_width, precision=precision)
            + flops.linear(rows, self.dim, self.num_k_heads, precision=precision)
        )
        return (
            projections
            + 2 * flops.linear(rows, self.dim, key_width, precision=precision)
            + flops.linear(rows, self.dim, value_width, precision=precision)
            + flops.chunk_delta_rule(
                workload,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                kind="kda",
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


@attrs.define
class KimiGatedDeltaNetConfig(KimiGatedDeltaNetConfigBase["KimiGatedDeltaNet"]):
    type: ClassVar = "KimiGatedDeltaNet"

    o_norm: NormConfigRegistry = attrs.field(
        factory=lambda: RMSNormConfig(eps=1e-5),
        converter=attrs.Converter(fill_o_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "KimiGatedDeltaNet":
        return KimiGatedDeltaNet(self)


class KimiGatedDeltaNet(PerHeadOptimizer2dModule, AttentionBase):
    config: KimiGatedDeltaNetConfigBase[Self]

    def __init__(self, config: KimiGatedDeltaNetConfigBase[Self]):
        super().__init__(config=config)
        self.per_head_projections = {
            "q_proj.weight": (0, config.num_k_heads),
            "k_proj.weight": (0, config.num_k_heads),
            "v_proj.weight": (0, config.num_v_heads),
            "o_proj.weight": (1, config.num_v_heads),
        }

        assert not config.bias, "bias must be False for KDA"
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
            bias=False,
        )
        self.k_conv1d = nn.Conv1d(
            in_channels=key_dim,
            out_channels=key_dim,
            groups=key_dim,
            kernel_size=config.conv_kernel_size,
            padding=config.conv_kernel_size - 1,
            bias=False,
        )
        self.v_conv1d = nn.Conv1d(
            in_channels=value_dim,
            out_channels=value_dim,
            groups=value_dim,
            kernel_size=config.conv_kernel_size,
            padding=config.conv_kernel_size - 1,
            bias=False,
        )

        input_reset = functools.partial(
            initialize_linear_normal,
            std=config.initialization.input_std,
        )

        def input_linear(in_features: int, out_features: int) -> nn.Linear:
            return LinearWithResetParameters(
                in_features,
                out_features,
                bias=False,
                reset_parameters_fn=input_reset,
            )

        self.q_proj = input_linear(config.dim, key_dim)
        self.k_proj = input_linear(config.dim, key_dim)
        self.v_proj = input_linear(config.dim, value_dim)

        self.f_a_proj = input_linear(config.dim, config.head_v_dim)
        self.f_b_proj = input_linear(config.head_v_dim, key_dim)
        self.b_proj = input_linear(config.dim, config.num_k_heads)

        self.g_a_proj = input_linear(config.dim, config.head_v_dim)
        self.g_b_proj = input_linear(config.head_v_dim, value_dim)
        self.o_norm = config.o_norm.build_module()
        self.o_proj = LinearWithResetParameters(
            value_dim,
            config.dim,
            bias=config.output_bias,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal,
                std=config.initialization.output_std,
            ),
        )

        self.a_log_bias = nn.Parameter(
            torch.empty(config.num_k_heads)
        )  # WD must be disabled
        self.dt_bias = nn.Parameter(torch.empty(key_dim))  # WD must be disabled

        self.kimi_gated_delta_rule_impl: KimiGatedDeltaRuleBase = FLAKimiGatedDeltaRule(
            config
        )

        self.reset_parameters()

    def apply_cp(
        self,
        config: CPConfig,
        cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        super().apply_cp(config, cp_mesh, comm_group)
        self.kimi_gated_delta_rule_impl = UlyssesKimiGatedDeltaRule(
            self.kimi_gated_delta_rule_impl, cp_mesh
        )

    def reset_parameters(self) -> None:
        # from FLA https://github.com/fla-org/flash-linear-attention/blob/e24400c538ff3d91d37e99403f7087282354db37/fla/layers/kda.py#L145
        with torch.no_grad():
            if self.config.zero_init_a_log_bias:
                self.a_log_bias.zero_()
            else:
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
        position_indices: Int[Tensor, " t"],
        max_position_idx: int,
        sequence_data: SequenceData,
        kv_x: Tensor | None = None,
        kv_sequence_data: SequenceData | None = None,
        state_cache: AttentionStateCache | None = None,
        attention_mask: AttentionMask | None = None,
    ) -> Float[Tensor, "t {self.config.dim}"]:
        """Forward pass of the kimi linear attention module.

        Returns:
            Tensor: Output tensor linear after attention.
        """
        if kv_x is not None or kv_sequence_data is not None:
            raise ValueError(
                "KimiGatedDeltaNet does not support cross-attention inputs"
            )
        if state_cache is not None and state_cache.sequence_data is not None:
            raise ValueError(
                "KimiGatedDeltaNet state cache does not use sequence metadata"
            )

        self.save_activation_stat("input", x, ReduceOp.ABSMAX)

        xq, xk, xv, xg, alpha, beta = (
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
            self.g_b_proj(self.g_a_proj(x)),
            self.f_b_proj(self.f_a_proj(x)),
            self.b_proj(x),
        )
        self.save_activation_stat("xq", xq, ReduceOp.ABSMAX)
        self.save_activation_stat("xk", xk, ReduceOp.ABSMAX)
        self.save_activation_stat("xv", xv, ReduceOp.ABSMAX)
        self.save_activation_stat("xg", xg, ReduceOp.ABSMAX)
        self.save_activation_stat("alpha", alpha, ReduceOp.ABSMAX)
        self.save_activation_stat("beta", beta, ReduceOp.ABSMAX)

        x = self.kimi_gated_delta_rule_impl(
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
        )
        self.save_activation_stat("gdn_out", x, ReduceOp.ABSMAX)

        xg = xg.view((*xg.shape[:-1], self.config.num_v_heads, self.config.head_v_dim))
        x = fused_norm_gate(x, self.o_norm, xg)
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

    def convert_state_dict_from_hf(
        self, state_dict: dict[str, Any], *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, Any]:
        return state_dict

    def convert_state_dict_to_hf(
        self, state_dict: dict[str, Any], *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, Any]:
        return state_dict

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (*(fqn for fqn, _ in get_named_parameters(self)),)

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

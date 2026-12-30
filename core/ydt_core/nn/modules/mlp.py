# flake8: noqa: F722
import abc
import functools
import math
from collections.abc import Callable, Sequence
from typing import ClassVar, Generic, Literal, Self, TypeVar

import attrs
import cattrs
import torch
from beartype import beartype
from cattrs.strategies import configure_tagged_union
from jaxtyping import Bool, Float
from torch import Tensor

from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.conversion import (
    CanonicalConversionContext,
    Combine,
    Conversion,
    ConversionMixin,
    HFConversionContext,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import initialize_linear_normal

from .feed_forward import (
    FeedForwardBase,
    FeedForwardConfigBase,
)
from .linear import LinearWithResetParameters

HF_MLP_PROJ_KEY_MAPPING = {
    "up_proj": "fc1",
    "down_proj": "fc2",
}

HF_GATED_MLP_PROJ_KEY_MAPPING = {
    "up_proj": "gate_proj",
    "gate_proj": "up_proj",
    "down_proj": "down_proj",
}


def _gpt_oss_silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


type ActivationFnName = Literal["SiLU", "GELUTanh", "GELU", "GPT-OSS-SiLU"]


ACTIVATION_FN_MAPPING: dict[
    ActivationFnName, Callable[[torch.Tensor], torch.Tensor]
] = {
    "SiLU": torch.nn.functional.silu,
    "GELUTanh": functools.partial(torch.nn.functional.gelu, approximate="tanh"),
    "GELU": torch.nn.functional.gelu,
    "GPT-OSS-SiLU": _gpt_oss_silu,
}


@attrs.define(slots=False)
class GatedLinearUnitConfig:
    activation_fn: ActivationFnName = attrs.field(
        kw_only=True, validator=attrs.validators.in_(ACTIVATION_FN_MAPPING)
    )
    activated_clip_min: float | None = None
    activated_clip_max: float | None = None
    linear_clip_min: float | None = None
    linear_clip_max: float | None = None
    linear_offset: float = 0.0

    def __attrs_post_init__(self) -> None:
        if not math.isfinite(self.linear_offset):
            raise ValueError("linear_offset must be finite")
        for branch, lower, upper in (
            ("activated", self.activated_clip_min, self.activated_clip_max),
            ("linear", self.linear_clip_min, self.linear_clip_max),
        ):
            if any(
                bound is not None and not math.isfinite(bound)
                for bound in (lower, upper)
            ):
                raise ValueError(f"{branch} clipping bounds must be finite")
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(f"{branch}_clip_min must not exceed {branch}_clip_max")

    def build_module(self) -> "GatedLinearUnit":
        return GatedLinearUnit(self)


def _clip(x: torch.Tensor, lower: float | None, upper: float | None) -> torch.Tensor:
    if lower is None and upper is None:
        return x
    return torch.clamp(x, min=lower, max=upper)


class GatedLinearUnit(CompiledModuleBase[CompileConfig]):
    def __init__(self, config: GatedLinearUnitConfig) -> None:
        super().__init__()
        self.act_fn = ACTIVATION_FN_MAPPING[config.activation_fn]
        self.activated_clip_min = config.activated_clip_min
        self.activated_clip_max = config.activated_clip_max
        self.linear_clip_min = config.linear_clip_min
        self.linear_clip_max = config.linear_clip_max
        self.linear_offset = config.linear_offset

    def forward(
        self,
        activated: torch.Tensor,
        linear: torch.Tensor,
        probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Omit ``probs`` when routing weights are applied during unpermute."""
        input_dtype = activated.dtype
        activated = _clip(activated, self.activated_clip_min, self.activated_clip_max)
        linear = _clip(linear, self.linear_clip_min, self.linear_clip_max)
        if self.linear_offset != 0.0:
            linear = linear + self.linear_offset

        output = self.act_fn(activated) * linear
        if probs is not None:
            output = output * probs.unsqueeze(-1)
        return output.to(dtype=input_dtype)


MLPModuleT_co = TypeVar("MLPModuleT_co", bound="MLP", covariant=True)


@attrs.define(slots=False)
class MLPConfigBase(
    FeedForwardConfigBase[MLPModuleT_co],
    Generic[MLPModuleT_co],  # noqa: UP046
):
    hidden_dim: int = attrs.field(kw_only=True)

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Two linears, D->H->D: 4NDH forward and 8NDH backward.

        N=tokens, D=dim, H=hidden_dim.
        """
        rows = sum(sequence_lengths)
        return flops.linear(
            rows, self.dim, self.hidden_dim, precision=precision
        ) + flops.linear(rows, self.hidden_dim, self.dim, precision=precision)


@attrs.define(slots=False)
class MLPConfig(MLPConfigBase["MLP"]):
    type: ClassVar = "MLP"
    activation_fn: Literal["SiLU", "GELUTanh", "GELU"] = attrs.field(kw_only=True)

    def build_module(self) -> "MLP":
        return MLP(self)


@pp_module_factory(physical_resource="GPU")
class MLP(ConversionMixin, FeedForwardBase):
    hf_projection_names: ClassVar = HF_MLP_PROJ_KEY_MAPPING
    config: MLPConfigBase[Self]

    def __init__(self, config: MLPConfigBase[Self]):
        super().__init__(config=config)
        if isinstance(config, MLPConfig):
            self.activation_fn = ACTIVATION_FN_MAPPING[config.activation_fn]
        self.up_proj = LinearWithResetParameters(
            config.dim,
            config.hidden_dim,
            bias=config.bias,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal,
                std=config.initialization.input_std,
            ),
        )
        self.down_proj = LinearWithResetParameters(
            config.hidden_dim,
            config.dim,
            bias=config.bias,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal,
                std=config.initialization.output_std,
            ),
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        /,
        *,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
    ) -> Float[torch.Tensor, "t {self.config.dim}"]:
        self.save_activation_stat("input", x, ReduceOp.ABSMAX)
        x = self.up_proj(x)
        self.save_activation_stat("up", x, ReduceOp.ABSMAX)
        x = self.down_proj(self.activation_fn(x))
        self.save_activation_stat("down", x, ReduceOp.ABSMAX)
        return x

    def canonical_conversion(self, ctx: CanonicalConversionContext) -> Conversion:
        return Combine(
            *(
                ctx.module(getattr(self, name), name, weight_dim=dim)
                for name, (_, dim) in self._projections().items()
            )
        )

    def hf_conversion(
        self,
        ctx: HFConversionContext,
        *,
        names: dict[str, str] | None = None,
    ) -> Conversion:
        names = names or {}
        return Combine(
            *(
                ctx.module(
                    getattr(self, name), name, names.get(prefix, prefix), weight_dim=dim
                )
                for name, (prefix, dim) in self._projections().items()
            )
        )

    def _projections(self) -> dict[str, tuple[str, int]]:
        return {
            name: (prefix, int(name == "down_proj"))
            for name, prefix in self.hf_projection_names.items()
        }

    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        return {key: Optimizer2DParam(value) for key, value in state_dict.items()}

    def reverse_transform_2d(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        return state_dict


GatedMLPModuleT_co = TypeVar("GatedMLPModuleT_co", bound="GatedMLP", covariant=True)


@attrs.define(slots=False)
class GatedMLPConfigBase(
    MLPConfigBase[GatedMLPModuleT_co],
    abc.ABC,
    Generic[GatedMLPModuleT_co],  # noqa: UP046
):
    glu: GatedLinearUnitConfig = attrs.field(
        kw_only=True,
        validator=attrs.validators.instance_of(GatedLinearUnitConfig),
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Three linears (up, gate, down): 6NDH forward and 12NDH backward.

        N=tokens, D=dim, H=hidden_dim.
        """
        return super().flops_per_batch(
            sequence_lengths, precision=precision
        ) + flops.linear(
            sum(sequence_lengths),
            self.dim,
            self.hidden_dim,
            precision=precision,
        )


class GatedMLPConfig(GatedMLPConfigBase["GatedMLP"]):
    type: ClassVar = "GatedMLP"

    def build_module(self) -> "GatedMLP":
        return GatedMLP(self)


@pp_module_factory(physical_resource="GPU")
class GatedMLP(MLP):
    hf_projection_names = HF_GATED_MLP_PROJ_KEY_MAPPING
    config: GatedMLPConfigBase[Self]

    def __init__(self, config: GatedMLPConfigBase[Self]):
        super().__init__(config=config)
        self.glu = config.glu.build_module()
        self.gate_proj = LinearWithResetParameters(
            config.dim,
            config.hidden_dim,
            bias=config.bias,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal,
                std=config.initialization.input_std,
            ),
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        /,
        *,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
    ) -> Float[torch.Tensor, "t {self.config.dim}"]:
        self.save_activation_stat("input", x, ReduceOp.ABSMAX)
        x, gate = self.up_proj(x), self.gate_proj(x)
        self.save_activation_stat("up", x, ReduceOp.ABSMAX)
        self.save_activation_stat("gate", gate, ReduceOp.ABSMAX)
        x = self.glu(x, gate)
        del gate
        self.save_activation_stat("gated_up", x, ReduceOp.ABSMAX)
        x = self.down_proj(x)
        self.save_activation_stat("down", x, ReduceOp.ABSMAX)
        return x


@attrs.define(slots=False)
class SwiGLUConfig(GatedMLPConfig):
    glu: GatedLinearUnitConfig = attrs.field(
        factory=lambda: GatedLinearUnitConfig(activation_fn="SiLU"),
        kw_only=True,
        validator=attrs.validators.instance_of(GatedLinearUnitConfig),
    )


@attrs.define(slots=False)
class GELUTanhConfig(MLPConfig):
    type: ClassVar = "GELUTanh"
    activation_fn: Literal["GELUTanh"] = "GELUTanh"


@attrs.define(slots=False)
class SiLUConfig(MLPConfig):
    type: ClassVar = "SiLU"
    activation_fn: Literal["SiLU"] = "SiLU"


type MLPConfigRegistry = (
    MLPConfig | GatedMLPConfig | SwiGLUConfig | GELUTanhConfig | SiLUConfig
)

configure_tagged_union(
    MLPConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
